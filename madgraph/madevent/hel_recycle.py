#!/usr/bin/env python3

import argparse
import atexit
import glob
import os
import re
import collections
from string import Template
from copy import copy
from itertools import product
from functools import reduce 

try:
     import madgraph
except:
     import internal.misc as misc
else:
     import madgraph.various.misc as misc
import mmap
try:
    from tqdm import tqdm
except ImportError:
    tqdm = misc.tqdm

    
def get_num_lines(file_path):
    fp = open(file_path, 'r+')
    buf = mmap.mmap(fp.fileno(),0)
    lines = 0
    while buf.readline():
        lines += 1
    return lines


# Default number of fortran statements per amplitude-chunk file; kept in step
# with export_v4.AMP_CHUNK_SIZE_DEFAULT, which this module cannot import (it is
# shipped stand-alone as bin/internal/hel_recycle.py). See the comment there.
AMP_CHUNK_SIZE_DEFAULT = 2000

# How many helicity rows the color stage gathers out of AMP at a time when it
# gathers at all (see HelicityRecycler.set_gather_lines). AMP is helicity major,
# so the rows of one amplitude are the adjacent entries and eight complex*16 are
# one 128 byte cache line: gathering a row on its own fetches one line per
# amplitude and uses 16 bytes of it, gathering eight fetches the same line once
# and uses all of it. Kept in step with the exporter's
# hel_recycling_gather_block, which the standalone color stage uses.
GATHER_BLOCK = 8

# ... and the size of AMP, in bytes, above which gathering pays at all. Below
# it the rows sharing a cache line are visited close enough together that the
# hardware already gets the reuse the gather is after, so the copy is a second
# pass over AMP for nothing. Measured on the color stage of the recycled matrix
# element, gathered against read in place: g g > g g g (AMP 14 kB) +35%,
# g g > g g g g (408 kB) +56%, g g > t t~ g g g (3.9 MB) -21%. A micro-benchmark
# of the same access pattern puts the crossover near 1.5 MB. Most madevent
# processes are far below that, so this leaves the plain loop alone for all but
# the largest matrix elements.
GATHER_MIN_BYTES = 2 * 1024 ** 2

# The markers the exporter puts around the HELAS block of an amplitude-chunk
# file, so that the unrolling below can read the calls back out of it.
AMP_CHUNK_BEGIN = 'HELAS CALLS BEGIN'
AMP_CHUNK_END = 'HELAS CALLS END'
AMP_CHUNK_CALL_RE = re.compile(r'^\s*CALL\s+ORIGAMP\d+_(\d+)\s*\(', re.IGNORECASE)


_CHUNK_COMMENT_RE = re.compile(r"^(\s*#|c\$|c$|(c\s+([^=]|$))|cf2py|c\-\-|c\*\*|\s*!|!\$)",
                               re.IGNORECASE)
_CHUNK_CONTINUATION_RE = re.compile(r"^(?:     )[$&]")


def chunk_statements(lines, chunk_size):
    """Group column-formatted fortran *lines* into slices of about *chunk_size*
    statements each. A slice boundary may only fall where a new statement
    starts at nesting depth zero: continuation lines stay with their statement,
    comments attach to the statement below them, and an IF(...)THEN block --
    which split_amps puts around a flavor-masked amplitude -- is never cut in
    half. Mirrors export_v4.chunk_fortran_statements.
    """

    def depth_change(line):
        code = line.upper().split('!')[0].strip()
        if code.startswith('IF') and code.endswith('THEN'):
            return 1
        if code.startswith('DO ') or code == 'DO':
            return 1
        if code.startswith(('ENDIF', 'END IF', 'ENDDO', 'END DO')):
            return -1
        return 0

    chunks = []
    current = []
    pending = []
    nb_statements = 0
    depth = 0
    for line in lines:
        if not line.strip() or _CHUNK_COMMENT_RE.search(line):
            pending.append(line)
            continue
        if _CHUNK_CONTINUATION_RE.match(line):
            (current if current else pending).append(line)
            continue
        if depth == 0 and nb_statements >= chunk_size and current:
            chunks.append(current)
            current = []
            nb_statements = 0
        current.extend(pending)
        pending = []
        current.append(line)
        nb_statements += 1
        depth = max(0, depth + depth_change(line))
    if pending:
        current.extend(pending)
    if current:
        chunks.append(current)
    return chunks


def get_subroutine_signature(text):
    """(name, argument list) of the first SUBROUTINE statement of *text*, with
    its continuation lines folded back in. The chunk template is written by the
    exporter, which is where the argument list of a chunk is decided (it
    depends on the crossing and flavor-mask holes), so it is read back from
    there rather than repeated here."""

    statement = ''
    for line in text.split('\n'):
        if not statement:
            if 'SUBROUTINE' not in line.upper():
                continue
            statement = line.strip()
        elif line[5:6] in ('$', '&'):
            statement += line[6:].strip()
        else:
            break
        if statement.endswith(')'):
            break
    head, _, args = statement.partition('(')
    return head.split()[-1], args.rsplit(')', 1)[0]


def read_amp_chunk_body(path):
    """Return the HELAS call lines of an amplitude-chunk file, i.e. what used
    to sit inline in the matrix element before the split."""

    body = []
    inside = False
    with open(path) as chunk_file:
        for line in chunk_file:
            if AMP_CHUNK_BEGIN in line.upper():
                inside = True
            elif AMP_CHUNK_END in line.upper():
                break
            elif inside:
                body.append(line)
    return body


def splice_amp_chunks(path):
    """Iterate over the lines of *path*, substituting the body of
    matrix<i>_origamp<k>.f wherever the matrix element calls it.

    The exporter can move the HELAS call sequence of matrix<i>_orig.f into
    files of its own; the unrolling below has to see that sequence, and it sees
    exactly the lines that used to be there.
    """

    directory = os.path.dirname(path) or '.'
    base = os.path.basename(path)[:-len('_orig.f')]
    skipping = False
    with open(path) as input_file:
        for line in input_file:
            if skipping:
                # the call is long enough to be wrapped as soon as the flavor
                # masks are threaded through it; its continuations must go with
                # it, or they would be folded onto the last spliced statement
                if _CHUNK_CONTINUATION_RE.match(line):
                    continue
                skipping = False
            match = AMP_CHUNK_CALL_RE.match(line)
            if not match:
                yield line
                continue
            skipping = True
            chunk = os.path.join(
                directory, '%s_origamp%s.f' % (base, match.group(1)))
            for chunk_line in read_amp_chunk_body(chunk):
                yield chunk_line

class Dialect:
    '''The language-specific text layer of the recycler.

    Everything between reading a call and writing it back -- the DAG, the
    helicity unfolding, the good-helicity and dead-amplitude filters, the
    amplitude split -- is language independent and lives outside this class.
    What a dialect owns is only: how to recognise a call and take it apart, how
    to put it back together, which argument holds what, and how a wavefunction
    or an amplitude is named. Subclass it to recycle a backend written in
    another language (see CppDialect for madmatrix).
    '''

    name = 'fortran'
    # the HELAS routines that build an external wavefunction (compared upper case)
    # VXXXXXR is VXXXXX with an axial-gauge reference momentum appended after
    # nsv; it is still an external wavefunction, and its first arguments are
    # the ones read here (P(0,i) and NHEL(i)). So are IXXXXXR and OXXXXXR, a
    # massive fermion whose spin axis is fixed by a reference momentum
    # (appended after the flavor): like the gauge of a vector, the reference
    # is the same for every helicity row, so that such a wavefunction still
    # depends on the helicity of its own leg only.
    external_routines = ('OXXXXX', 'IXXXXX', 'VXXXXX', 'SXXXXX', 'VXXXXXR',
                         'OXXXXXR', 'IXXXXXR')
    # which argument of a call receives its result
    output_index = -1
    # which argument of an external call carries the helicity
    helicity_index = 2
    # Whether a physical line can be continued on the next one, so that the
    # reader has to hold a line back before it can act on it.
    needs_lookahead = True
    # Whether the source being read carries the things only a fortran
    # matrix_orig.f has: the DATA (NHEL table, the color flow block, the AMP2
    # block, and the two chunkers that cut the written file up afterwards. A
    # backend that hands its helicity table in and keeps its color stage out of
    # the recycled block sets this False.
    fortran_blocks = True

    # -- taking a call apart -------------------------------------------------
    def called_function(self, line):
        '''The name of the routine this line calls, or None.'''
        if 'CALL' not in line.upper():
            return None
        return get_called_function(line)

    def arguments(self, line):
        '''The call's arguments, in order, blanks stripped.'''
        return get_arguments(line)

    def output_position(self, args):
        '''Which argument of this call receives its result.'''
        return self.output_index

    def output_name(self, args):
        '''The name the call writes its result to.'''
        return args[self.output_position(args)].replace(' ', '')

    def is_amplitude(self, function):
        '''Whether a routine name is an amplitude (rather than a current).'''
        return function.split('_')[-1] == '0'

    # -- putting it back together --------------------------------------------
    def apply_args(self, line, all_args):
        '''`line` re-emitted once per argument list in `all_args`.'''
        return apply_args(line, all_args)

    def wavefunction_name(self, num):
        return 'W(%d)' % num

    def amplitude_name(self, num, diag):
        return 'AMP(%d,%d)' % (num, diag)

    # -- reading the meaning of an argument ----------------------------------
    def external_leg(self, args):
        '''The 1-based leg number an external call builds, read off its
        momentum argument.'''
        return int(re.findall(r'P\(0,(\d+)\)', args[0])[0])

    def external_helicity_leg(self, args):
        '''The 1-based leg whose helicity the external call reads, or None when
        the call takes no helicity at all (a scalar).'''
        helicity = args[self.helicity_index]
        if 'NHEL' not in helicity.upper():
            return None
        return int(re.search(r'\(.*?\)', helicity).group()[1:-1])

    def helicity_literal(self, hel):
        '''How a fixed helicity value is written in place of the table read.'''
        return int_to_string(hel)

    def set_external_helicity(self, args, hel):
        '''`args` with the helicity table read replaced by the fixed value
        `hel`. A scalar has no helicity argument to replace; fortran overwrites
        the slot the output name is about to take anyway, which is why this is
        unconditional here.

        A crossing-aware matrix element passes the NSF flag of leg i as
        <nsf>*IC(i) (helas_call_writers, use_crossing_ic). A crossed call
        evaluates each row with the legs that changed side negated
        (APPLY_CROSSING_ROWS), so the baked helicity takes the same IC(i)
        factor.'''
        leg = self.external_helicity_leg(args)
        args[self.helicity_index] = self.helicity_literal(hel)
        if leg is not None and len(args) > 3 and \
                re.search(r'\*\s*IC\(\s*%d\s*\)' % leg, args[3], re.I):
            args[self.helicity_index] += '*IC(%d)' % leg
        return args

    def amplitude_diagram(self, line, args):
        '''The diagram number an amplitude call writes into.'''
        return int(re.search(r'\(.*?\)', self.output_name(args)).group()[1:-1])

    # -- line shape ----------------------------------------------------------
    def is_continuation(self, line):
        '''Whether this physical line continues the previous one.'''
        try:
            return line[5] == '$'
        except IndexError:
            return False

    def join_continuation(self, line, continuation):
        return undo_multiline(line, continuation)

    def wrap(self, line):
        '''Break a written line so the compiler accepts it.'''
        return do_multiline(line)

    def comment(self, text):
        return '! %s' % text

    def helicity_row(self, row, old_row, hel_comb):
        '''One line of the recycled helicity table: the row's index in the
        ORIGINAL table followed by the helicity of each leg.'''
        formatted_hel = [f'{hel}' if hel < 0 else f' {hel}' for hel in hel_comb]
        return ('      DATA (NHEL(I,%d),I=0,%d) /%d,%s/'
                % (row, len(hel_comb), old_row, ','.join(formatted_hel)))

    def skip_line(self, line):
        '''Whether the reader should ignore this line of the original source
        entirely (a block the dialect has already taken for itself).'''
        return False

    def render_external(self, line, wav):
        '''The text one copy of an external wavefunction turns into.'''
        return self.apply_args(line, [wav.args])

    def render_internal(self, line, wav):
        '''The text one copy of an internal wavefunction turns into.'''
        return self.apply_args(line, [wav.args])

    def internal_guard(self, line):
        '''The opening of the block every copy of an internal wavefunction
        goes in, or None. The copies of one call are written next to each
        other, and the recycler puts the ones that survive the pruning under
        that one opening (HelicityRecycler.join_calls).'''
        return None

    def gluon_tag(self, line):
        '''What the exporter says of a three-gluon vertex that is written with
        hand-written routines (CppDialect), None for a call written as it is
        read.'''
        return None

    def amplitude_flavour_mask(self, line):
        '''The grouped flavours an amplitude call contributes to, None for all
        of them (the only case of a language without flavour masks).'''
        return None

    def amplitude_flavour_words(self, line):
        '''The number of 64-bit words of that mask.'''
        return 1

    def copy_guard(self, mask, nwords):
        '''The opening of the block of the copies of a wavefunction that only
        the grouped flavours of mask need (HelicityRecycler.copy_masks), or
        None when the language does not guard them.'''
        return None

    # -- the amplitude split (P1N) -------------------------------------------
    def render_amplitudes(self, line, new_amps, gauge, amp_splt):
        '''The whole text one amplitude call turns into once unfolded over the
        helicity rows that keep it.'''
        if amp_splt:
            return split_amps(line, new_amps, gauge=gauge)
        return apply_args(line, [amp.args for amp in new_amps])


class CppDialect(Dialect):
    '''The C++ the madmatrix backend writes its HELAS calls in.

    Differences from fortran, all of them local to the text:
      - a call is `NAME<TEMPLATE, ARGS>( a, b, ... );`, so the argument list
        starts after a balanced <...> and commas inside it are not separators;
      - the result is not always the last argument: an external ends with its
        leg index (`..., aloha_obj[5], 4 );`);
      - the helicity is `hel_sv[k]` (or `cHel[ihel][k]`), and a scalar external simply has no
        helicity argument at all rather than a slot to overwrite;
      - every amplitude writes the same scratch `&amp_fp[0]`, so the row an
        unfolded amplitude belongs to cannot be carried by its name. It is
        carried by the object, and the fold of that amplitude into the row's
        color flows -- which the exporter emitted next to the call, with a
        ${row} hole -- is written out here, once per row.
    '''

    name = 'cpp'
    fortran_blocks = False
    needs_lookahead = False
    # the fold of one amplitude into the color flows and the multichannel
    # numerators, as the exporter wrote it next to the call: a ${row} hole per
    # diagram number. Filled by read_folds().
    FOLD_BEGIN = '//HRFOLD'
    FOLD_END = '//HRENDFOLD'
    # the same device for a crossed external, whose NSF blend is more than one
    # line; keyed by the leg rather than the diagram
    EXT_BEGIN = '//HREXT'
    EXT_END = '//HRENDEXT'

    _CALL = re.compile(r'^\s*([A-Za-z_]\w*)\s*[<(]')
    # the helicity of leg k: hel_sv[k] (one per SIMD lane), or cHel[ihel][k]
    _HELICITY = re.compile(r'(?:cHel\s*\[\s*ihel\s*\]|hel_sv)\s*\[\s*(\d+)\s*\]')
    _SLOT = re.compile(r'^&?(?:aloha_obj|amp_fp)\s*\[')

    def __init__(self):
        self.folds = {}
        self.externals = {}
        self._in_block = False
        # Where a line's argument list starts and ends, and what it splits into.
        # Every one of these is asked once per COPY of the call -- get_deps,
        # get_new_args and get_obj each re-ask, and so does every rendering --
        # so at high multiplicity the char loops below are the whole cost of the
        # recycling step. The fortran dialect caches for the same reason.
        self._span_cache = {}
        self._args_cache = {}
        # {flavoured-coupling argument (flvCOUPs[i], flvCOUPs_dep[i]): its
        # (k1, k2) pairs, or None when unknown}: a group whose P1N current
        # would have a fermion output is not split when its vertex has a
        # coupling whose table that current cannot follow (p1n_flavour_safe).
        # Set by the exporter, which has the tables.
        self.p1n_flavour_tables = {}

    @staticmethod
    def p1n_flavour_safe(pairs, several=False):
        '''Whether a P1N current with a fermion output can follow the flavour
        coupling made of the (k1, k2) pairs (0-based; k1 the flavour of the
        table's first fermion, whose slot holds the value).

        A P1N current knows only the flavour x of its fermion input and has to
        give its output ONE flavour, which the member amplitudes then compare
        with their peeled leg. The full vertex (_0) is non-zero for the pair
        (x, y) of its F1 and F2 when k1=x, k2=y is in the table (the routines
        read it in that one orientation, as it is filled). A current with an
        F1 input reads the partner in partner1, which keeps one k2 per k1, one
        with an F2 input in partner2, which keeps one k1 per k2: a flavour
        with two partners would lose one of them. So every x must have at
        most one partner, checked over both orientations together (a little
        stricter than needed). With several couplings (one vertex, several
        Lorentz structures) the _0 routine needs partner1[x] == partner2[x]
        == y, which the P1N current follows only for a symmetric table.'''
        partners = {}
        forward, backward = {}, {}
        for k1, k2 in pairs:
            partners.setdefault(k1, set()).add(k2)
            partners.setdefault(k2, set()).add(k1)
            forward.setdefault(k1, set()).add(k2)
            backward.setdefault(k2, set()).add(k1)
        if any(len(ys) > 1 for ys in partners.values()):
            return False
        if several and forward != backward:
            return False
        return True

    def p1n_follows_flavour(self, args):
        '''Whether the P1N current with a fermion output of a vertex called
        with `args` gives every member amplitude its flavour (see
        p1n_flavour_safe); True when the vertex has no flavoured coupling.'''
        flavoured = [arg for arg in args if arg in self.p1n_flavour_tables]
        for arg in flavoured:
            pairs = self.p1n_flavour_tables[arg]
            if pairs is None or not self.p1n_flavour_safe(
                    pairs, several=len(flavoured) > 1):
                return False
        return True

    # -- taking a call apart -------------------------------------------------
    def called_function(self, line):
        stripped = line.split('//')[0].strip()
        if not stripped.endswith(';'):
            return None
        match = self._CALL.match(stripped)
        if not match or self._arg_start(stripped) is None:
            return None
        return match.group(1)

    def _span(self, line):
        '''(start, end) of the argument list: the first '(' outside a template
        and the ')' that closes it, or (None, None).'''
        try:
            return self._span_cache[line]
        except KeyError:
            pass
        start = None
        depth = 0
        previous = ''
        for i, char in enumerate(line):
            if char == '<':
                depth += 1
            elif char == '>' and previous != '-':   # not the arrow of a->b
                depth -= 1
            elif char == '(' and depth == 0:
                start = i
                break
            previous = char
        end = None
        if start is not None:
            depth = 0
            for i in range(start, len(line)):
                if line[i] == '(':
                    depth += 1
                elif line[i] == ')':
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
        span = (start, end)
        if len(self._span_cache) >= self._CACHE_SIZE:
            self._span_cache.clear()
        self._span_cache[line] = span
        return span

    _CACHE_SIZE = 64

    @classmethod
    def _arg_start(cls, line):
        '''Where the argument list opens (kept for callers that only want it).'''
        return cls()._span(line)[0]

    def arguments(self, line):
        try:
            return list(self._args_cache[line])
        except KeyError:
            pass
        start, _end = self._span(line)
        if start is None:
            return ['']
        depth = 0
        args = ['']
        for char in line[start:]:
            if char in '([{':
                depth += 1
                if depth == 1:
                    continue        # the '(' that opens the list
            elif char in ')]}':
                depth -= 1
                if depth == 0:
                    break           # the ')' that closes it
            elif char == ',' and depth == 1:
                args.append('')
                continue
            if char != ' ':
                args[-1] += char
        if len(self._args_cache) >= self._CACHE_SIZE:
            self._args_cache.clear()
        self._args_cache[line] = args
        return list(args)

    def output_position(self, args):
        for i in range(len(args) - 1, -1, -1):
            if self._SLOT.match(args[i]):
                return i
        return -1

    # -- putting it back together --------------------------------------------
    def apply_args(self, line, all_args):
        start, end = self._span(line)
        head, tail = line[:start], line[end + 1:]
        return ''.join('%s( %s )%s' % (head, ', '.join(args), tail.rstrip('\n'))
                       for args in all_args)

    def wavefunction_name(self, num):
        return 'aloha_obj[%d]' % (num - 1)

    def amplitude_name(self, num, diag):
        # every amplitude goes through the one scratch; which row it belongs to
        # is on the object (set_name keeps it), not in the text
        return '&amp_fp[0]'

    # -- reading the meaning of an argument ----------------------------------
    def external_leg(self, args):
        # the leg index follows the output slot: `..., aloha_obj[5], 4 );`,
        # and vxxxxxr adds its reference leg after it (`..., 4, 0 );`)
        return int(args[self.output_position(args) + 1]) + 1

    def external_helicity_leg(self, args):
        for arg in args:
            match = self._HELICITY.search(arg)
            if match:
                return int(match.group(1)) + 1
        return None

    def helicity_literal(self, hel):
        # the external wavefunctions take a helicity per SIMD lane (fptype_amp_sv):
        # the row's own, the same in every lane
        return '( fptype_amp_sv{} + %d )' % hel

    def set_external_helicity(self, args, hel):
        for i, arg in enumerate(args):
            if self._HELICITY.search(arg):
                args[i] = self.helicity_literal(hel)
                break               # a scalar has none: nothing to replace
        return args

    _AMP_TAG = re.compile(r'//\s*HRAMP\s+(\d+)(?:\s+(\d+(?:,\d+)*))?'
                          r'(?:\s+flv=(0x[0-9a-fA-F]+))?')
    # the grouped flavours an internal wavefunction is needed for, when not all
    # of them: the exporter writes it after the call (MadMatrix
    # super_get_matrix_element_calls), see internal_guard
    _WF_TAG = re.compile(r'\s*//\s*HRWF\s+flv=(0x[0-9a-fA-F]+)')
    # the runtime test of a grouped flavour mask of one 64-bit word
    FLAVOUR_GUARD = 'if( ( 0x%xULL >> iflavor ) & 0x1ULL ) {'

    @classmethod
    def flavour_guard(cls, mask, nwords=1):
        '''The opening `if( ... ) {` of the runtime test of bit iflavor of a
        grouped flavour mask, as the exporter writes it in the plain calls
        (MadMatrixUFOHelasCallWriter) and the recycler around every copy of a
        masked amplitude. A subprocess of more than 64 flavour groups has a
        mask of nwords 64-bit words, and the word of iflavor is picked by a
        chain of conditionals: a 64-bit word shifted by 64 or more is
        undefined. (iflavor is the grouped flavour index of the page,
        constant across a SIMD vector.)'''
        if nwords <= 1:
            return cls.FLAVOUR_GUARD % mask
        words = [(mask >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(nwords)]
        expr = '( 0x%xULL >> ( iflavor - %d ) )' % (words[-1], 64 * (nwords - 1))
        for i in reversed(range(nwords - 1)):
            shift = 'iflavor' if i == 0 else '( iflavor - %d )' % (64 * i)
            expr = 'iflavor < %d ? ( 0x%xULL >> %s ) : %s' % (64 * (i + 1),
                                                             words[i], shift, expr)
        return 'if( ( %s ) & 0x1ULL ) {' % expr

    @staticmethod
    def flavour_mask_text(mask, nwords=1):
        '''A grouped flavour mask as the flv= of an //HRAMP tag: its hex
        digits, padded to 16 per word when it has more than one word, which is
        how amplitude_flavour_words reads the number of words back.'''
        if nwords <= 1:
            return '0x%x' % mask
        return '0x%0*x' % (16 * nwords, mask)

    def amplitude_diagram(self, line, args):
        # the scratch every amplitude writes to cannot say which diagram it is,
        # so the exporter tags the call with it
        return int(self._AMP_TAG.search(line).group(1))

    def amplitude_spins(self, line):
        '''The spin (2s+1) of each wavefunction argument of an amplitude call,
        in argument order, as the exporter tagged it; None when it did not.'''
        match = self._AMP_TAG.search(line)
        if not match or not match.group(2):
            return None
        return tuple(int(spin) for spin in match.group(2).split(','))

    def amplitude_flavour_mask(self, line):
        '''The grouped flavours (bit iflavor) an amplitude call contributes to,
        as the exporter tagged it (flv=0x...); None when it contributes to all
        of them.'''
        match = self._AMP_TAG.search(line)
        if not match or not match.group(3):
            return None
        return int(match.group(3), 16)

    def amplitude_flavour_words(self, line):
        '''The number of 64-bit words of the flavour mask on an amplitude's
        tag (see flavour_mask_text): 1 unless it is padded beyond 16 digits.'''
        match = self._AMP_TAG.search(line)
        if not match or not match.group(3):
            return 1
        return max(1, (len(match.group(3)) - 2 + 15) // 16)

    # -- line shape ----------------------------------------------------------
    def is_continuation(self, line):
        return False

    def wrap(self, line):
        return line

    def comment(self, text):
        return '// %s' % text

    def helicity_row(self, row, old_row, hel_comb):
        # The runtime helicity table (cHel) is not the recycler's to write: it
        # already holds every row of the process. What the recycled block needs
        # is which of those rows it built, and in what order -- the exporter
        # writes that from the same list it hands in as good_elements. Left
        # here as a comment so the generated source says it too.
        return '  // recycled row %d is helicity row %d: %s' % (
            row - 1, old_row - 1, ' '.join('%+d' % hel for hel in hel_comb))

    # -- the per-row fold ----------------------------------------------------
    def read_folds(self, path):
        '''Take the tail blocks out of the original source.

        Some of what a call turns into is not itself a call and so cannot be
        unfolded as one, but still has to be written once per copy: the fold of
        an amplitude into ITS helicity row's color flows, and the NSF blend of a
        crossed external. The exporter writes both next to the call they belong
        to, with ${row} / ${hel} / ${out} holes, and they are read here -- ahead
        of the single streaming pass that then has to skip them -- and stamped
        out by render_amplitudes / render_external below.'''
        self.folds, self.externals = {}, {}
        target, key = None, None
        with open(path) as source:
            for line in source:
                stripped = line.strip()
                if stripped.startswith(self.FOLD_BEGIN):
                    target, key = self.folds, int(stripped[len(self.FOLD_BEGIN):])
                    target[key] = []
                elif stripped.startswith(self.EXT_BEGIN):
                    target, key = self.externals, int(stripped[len(self.EXT_BEGIN):])
                    target[key] = []
                elif stripped.startswith((self.FOLD_END, self.EXT_END)):
                    target = None
                elif target is not None:
                    target[key].append(line.rstrip('\n'))
        return self.folds

    def skip_line(self, line):
        stripped = line.strip()
        if stripped.startswith((self.FOLD_BEGIN, self.EXT_BEGIN)):
            self._in_block = True
            return True
        if stripped.startswith((self.FOLD_END, self.EXT_END)):
            self._in_block = False
            return True
        return self._in_block

    # Below this many amplitudes sharing one partial contraction the split is a
    # net loss: the P1N call and its scratch cost more than the vertex
    # evaluations they save. Measured in the fortran backend, same conclusion.
    # MG_HR_P1N_MIN overrides it, which is how the split is exercised on a
    # process whose sharing is too shallow to reach the default.
    P1N_MIN_SHARING = int(os.environ.get('MG_HR_P1N_MIN', 4))
    # the ALOHAOBJ the partial contraction is written into (declared once by
    # the recycled function's template)
    P1N_SCRATCH = '_p1n'
    _SLOT_INDEX = re.compile(r'aloha_obj\[(\d+)\]')

    def is_wavefunction(self, arg):
        return arg.startswith('aloha_obj[')

    def _amp_fold(self, amp):
        row = amp.numbers[0] - 1
        return [Template(fold).safe_substitute(row=row)
                for fold in self.folds.get(amp.diag_num, ())]

    @staticmethod
    def peel_components(spin, gauge='U'):
        """(fermion, components) of the current a P1N leaves on a leg whose
        wavefunction has spin `spin` (2s+1, as the exporter tags it): the
        components each member's dot product runs over; None for spin 3/2 and 2,
        which are not split (as in fortran).

        The spin is the particle's, never read off the routine name: the letters
        of a Lorentz name (FFV1, VVS1) are a naming convention of the UFO
        generators, not part of the format. The FD gauge changes two things: a
        vector has five components, the fifth its Goldstone (which the Goldstone
        structures of a combined vertex such as VVV1_VSV2_VSS1 write), and a
        scalar keeps its value in that same fifth component (the fortran
        CombineAmpFD / CombineAmpS of aloha_functions_fd.f).
        """
        fd = gauge == 'FD'
        if spin == 2:
            return True, (0, 1, 2, 3)
        if spin == 3:
            return False, (0, 1, 2, 3, 4) if fd else (0, 1, 2, 3)
        if spin == 1:
            return False, (4,) if fd else (0,)
        return None

    def _whole_amplitude(self, line, amp):
        return [self.apply_args(line, [amp.args]).rstrip('\n')] + self._amp_fold(amp)

    def _p1n_group(self, line, group, peel, gauge='U'):
        """One partial contraction shared by a group of amplitudes.

        The vertex is evaluated once with the peeled leg left off -- that is
        what <ROOT>P1N_<peel+1> is -- and each amplitude of the group is then
        the plain dot product of that current with its own peeled wavefunction.

        The flavour test is NOT uniform across peel positions, and getting it
        backwards is silent: a P1N whose output is a BOSON applies the
        amplitude's own flv_index test itself and zeroes the current (and never
        sets the output's own flv_index), so testing again here would read a
        stale index and could kill a non-zero amplitude; one whose output is a
        FERMION propagates the partner's flv_index instead and defers the test,
        so it has to be made here.
        """
        head = line.split('(')[0]
        match = re.match(r'^(\s*)([A-Za-z_]\w*)_0\s*<([^>]*)>', head)
        if not match:
            return None
        indent, root, template = match.groups()
        access = [t.strip() for t in template.split(',')]
        # the vertex writes an amplitude, the current does not: keep the
        # wavefunction and coupling access classes, drop the amplitude one
        access = [access[0], access[-1]]
        if root.startswith('ALOHA_'):
            # a long name ALOHA hashes: its P1N is another hash, not <root>P1N_
            return None
        spins = self.amplitude_spins(line)
        if spins is None or peel >= len(spins):
            return None
        peeled = self.peel_components(spins[peel], gauge)
        if peeled is None:
            return None
        fermion, comps = peeled
        if fermion and not self.p1n_follows_flavour(group[0].args):
            return None
        args = list(group[0].args)
        args.pop(peel)
        args[-1] = self.P1N_SCRATCH
        lines = ['%s{' % indent,
                 '%s  %sP1N_%d<%s>( %s );'
                 % (indent, root, peel + 1, ', '.join(access), ', '.join(args)),
                 '%s  const cxtype_sv* _pt = %s::kernelAccessConst( %s.w );'
                 % (indent, access[0], self.P1N_SCRATCH)]
        if self.TABLES:
            table = self._p1n_table(group, peel, indent, access[0], comps,
                                    fermion)
            if table is not None:
                return lines[:2] + table + ['%s}' % indent]
        dot = ' + '.join('_pt[%d] * _pw[%d]' % (i, i) for i in comps)
        for amp in group:
            peeled = amp.args[peel]
            lines.append('%s  { const cxtype_sv* _pw = %s::kernelAccessConst( %s.w );'
                         % (indent, access[0], peeled))
            if fermion:
                lines.append('%s    amp_sv[0] = ( %s.flv_index != %s.flv_index'
                             ' || %s.flv_index == -1 ) ? cxzero_sv() : ( %s ); }'
                             % (indent, self.P1N_SCRATCH, peeled,
                                self.P1N_SCRATCH, dot))
            else:
                lines.append('%s    amp_sv[0] = %s; }' % (indent, dot))
            lines.extend(self._amp_fold(amp))
        lines.append('%s}' % indent)
        return lines

    # -- the tabulated split ---------------------------------------------
    # At high multiplicity the recycled block is mostly the members of the P1N
    # groups -- one dot product per member and the member's fold into its row's
    # color flows -- written out as straight-line code: 90% of the 1.29M
    # statements of g g > t t~ g g g. That code is run once per event page and
    # is far bigger than the caches, so it is fetched from memory every time
    # and the processor idles (IPC 0.7). Written as tables instead -- which
    # wavefunction and row each member is, which table entry and coefficient
    # each fold adds to -- the same work is one small loop (hr_p1n_fold in
    # HelRecyclingTables.h) over data read in order. The folds are read back
    # from the text the exporter wrote; a group with a fold this does not
    # recognise keeps the straight-line form.
    TABLES = True               # the exporter's --hel_recycling_tables
    _FOLD_JAMP = re.compile(r'^\s*(jampAll_sv|jampTmpAll_sv|ampAll_sv)\[\( (\d+) \* nParity'
                            r' \+ iParity \) \* (\w+) \+ (\d+)\] ([+-]?)= (.*)amp_sv\[0\];\s*$')
    _FOLD_NUM = re.compile(r'^\s*numAll_sv\[\( (\d+) \* nParity \+ iParity \)'
                           r' \* ndiagrams \+ (\d+)\] \+= cxabs2\( amp_sv\[0\] \);\s*$')
    _FOLD_SKIP = ('if( storeChannelWeights )', '{', '}')
    _COEF_TEXT = re.compile(r'^[-+0-9.eE*/(), ]*$')
    _COEF_NAMES = re.compile(r'\b(?:cxtype_amp|cxtype|fptype)\b')
    # what a fold entry is packed into: kind (2 bits: jampAll_sv, jampTmpAll_sv,
    # numAll_sv, a store into ampAll_sv), how it adds (2 bits: +=, -=, += real *,
    # += complex *), the coefficient in the group's own table (8 bits), the
    # index (20 bits)
    HR_KINDS = {'jampAll_sv': 0, 'jampTmpAll_sv': 1, 'ampAll_sv': 3}
    HR_NUM = 2
    HR_STORE = 3
    HR_MAX_INDEX = 1 << 20
    HR_MAX_COEF = 1 << 8

    @classmethod
    def fold_coefficient(cls, text):
        """The complex value of the C++ factor in front of amp_sv[0] ('' is 1),
        or None for anything but numbers and the complex constructors."""
        text = text.strip()
        if text.endswith('*'):
            text = text[:-1].strip()
        if text in ('', '+'):
            return complex(1)
        if text == '-':
            return complex(-1)
        if not cls._COEF_TEXT.match(cls._COEF_NAMES.sub('', text)):
            return None
        try:
            value = eval(text, {'__builtins__': {}},
                         {'cxtype_amp': complex, 'cxtype': complex, 'fptype': float})
        except Exception:
            return None
        return complex(value)

    def parse_fold(self, amp):
        """[(kind, index, value)] of the fold of `amp` at its row, value None for
        a multichannel numerator, plus the stride of the jampTmpAll_sv rows (0
        when unused); or None when a line is not one of the shapes the exporter
        writes."""
        row = amp.numbers[0] - 1
        entries, ntmp = [], 0
        for line in self._amp_fold(amp):
            stripped = line.strip()
            if stripped in self._FOLD_SKIP:
                continue
            match = self._FOLD_NUM.match(line)
            if match:
                if int(match.group(1)) != row:
                    return None
                entries.append((self.HR_NUM, int(match.group(2)), None))
                continue
            match = self._FOLD_JAMP.match(line)
            if not match:
                return None
            target, frow, stride, index, sign, factor = match.groups()
            if int(frow) != row:
                return None
            if (target == 'ampAll_sv') != (sign == '' and factor.strip() == ''):
                return None             # a store, and only a store
            if target == 'jampAll_sv':
                if stride != 'njampso':
                    return None
            else:
                if not stride.isdigit() or (ntmp and int(stride) != ntmp):
                    return None
                ntmp = int(stride)
            value = self.fold_coefficient(factor)
            if value is None:
                return None
            entries.append((self.HR_KINDS[target], int(index),
                            -value if sign == '-' else value))
        return entries, ntmp

    @classmethod
    def pack_fold(cls, kind, index, value, coefs):
        """One fold entry as the 32 bits hr_fold_amp reads, adding its
        coefficient to `coefs` (the group's table of distinct values) when it
        needs one; None when it does not fit."""
        if index >= cls.HR_MAX_INDEX:
            return None
        op, coef = 0, 0
        if value is not None and kind != cls.HR_STORE:
            if value == 1:
                op = 0
            elif value == -1:
                op = 1
            else:
                op = 2 if value.imag == 0 else 3
                if value not in coefs:
                    coefs.append(value)
                coef = coefs.index(value)
                if coef >= cls.HR_MAX_COEF:
                    return None
        return (kind << 30) | (op << 28) | (coef << 20) | index

    @staticmethod
    def _double(value):
        text = repr(float(value))
        return text if ('.' in text or 'e' in text or 'n' in text) else text + '.'

    def _p1n_table(self, group, peel, indent, w_access, comps, fermion,
                   x_slots=None):
        """The members of a P1N group and their folds as tables, and the call
        that runs them (after the P1N call itself); None when a member cannot be
        tabulated. x_slots: the tensors of the peeled gluons (_gluon_group)."""
        members, folds, coefs, ntmp, table = [], [], [], 0, set()
        for amp in group:
            match = self._SLOT_INDEX.fullmatch(amp.args[peel])
            parsed = self.parse_fold(amp)
            if match is None or parsed is None:
                return None
            entries, stride = parsed
            if stride:
                if ntmp and stride != ntmp:
                    return None
                ntmp = stride
            table.update(kind for kind, _index, _value in entries
                         if kind in (1, self.HR_STORE))
            if len(table) > 1:
                return None             # one second table per group
            packed = [self.pack_fold(kind, index, value, coefs)
                      for kind, index, value in entries]
            if any(p is None for p in packed) or len(packed) >= 1 << 16:
                return None
            members.append('{ %s, %d, %d }' % (match.group(1), amp.numbers[0] - 1,
                                               len(packed)))
            folds.extend(packed)
        cvalues = []
        for value in coefs:
            cvalues += [self._double(value.real), self._double(value.imag)]
        second = 'ampAll_sv' if self.HR_STORE in table else 'jampTmpAll_sv'
        if x_slots is not None:
            call = [
                '%s  static constexpr unsigned int hrX[] = { %s };'
                % (indent, ', '.join('%du' % slot for slot in x_slots)),
                '%s  hr_p1n_fold_x<%s>( %s, %s, aloha_obj, x_sv, hrM, hrX, %d, hrF,'
                ' hrC, %d, jampAll_sv, %s, numAll_sv, iParity, storeChannelWeights );'
                % (indent, w_access, self.P1N_SCRATCH, self.GLUON_X1N,
                   len(members), ntmp or 1, second)]
        else:
            call = [
                '%s  hr_p1n_fold<%s, %d, %s%s>( %s, aloha_obj, hrM, %d, hrF, hrC, %d,'
                ' jampAll_sv, %s, numAll_sv, iParity, storeChannelWeights );'
                % (indent, w_access, len(comps), 'true' if fermion else 'false',
                   ', %d' % comps[0] if comps[0] else '',
                   self.P1N_SCRATCH, len(members), ntmp or 1, second)]
        return ['%s  static constexpr HrMember hrM[] = { %s };'
                % (indent, ', '.join(members)),
                '%s  static constexpr unsigned int hrF[] = { %s };'
                % (indent, ', '.join('0x%xu' % f for f in folds) or '0u'),
                '%s  static constexpr double hrC[] = { %s };'
                % (indent, ', '.join(cvalues) or '0.')] + call

    def render_amplitudes(self, line, new_amps, gauge, amp_splt):
        '''One amplitude, once per helicity row that keeps it: the call into the
        shared scratch, then that row's fold. With amp_splt, the rows that share
        every leg but one get the vertex evaluated once between them.

        An amplitude of a flavour-merged process that only some flavours have
        (flv= on its tag) is guarded with their mask, every copy, P1N groups
        and folds alike, as the plain calls guard it (see
        MadMatrixUFOHelasCallWriter.super_get_matrix_element_calls).'''
        plan = plan_amp_split(new_amps, self.is_wavefunction) if amp_splt else None
        out = []
        gluon = self.gluon_tag(line)
        if new_amps and gluon is not None:
            out = self._gluon_amplitudes(line, new_amps, plan, gluon)
        elif plan is None:
            for amp in new_amps:
                out.extend(self._whole_amplitude(line, amp))
        else:
            peel, groups = plan
            for group in groups:
                split = (self._p1n_group(line, group, peel, gauge)
                         if len(group) >= self.P1N_MIN_SHARING else None)
                if split is None:
                    for amp in group:
                        out.extend(self._whole_amplitude(line, amp))
                else:
                    out.extend(split)
        mask = self.amplitude_flavour_mask(line)
        if mask is not None and out:
            indent = re.match(r'\s*', out[0]).group(0)
            guard = self.flavour_guard(mask, self.amplitude_flavour_words(line))
            out = ['%s%s' % (indent, guard)] + \
                  ['  ' + text for text in out] + ['%s}' % indent]
        return '\n'.join(out) + '\n'

    # -- the hand-written three-gluon vertices ----------------------------------
    # The exporter tags the call of a QCD three-gluon vertex //HRGLUON <coup4>
    # (gluon_vertices.GluonCalls). It is read as the ALOHA call it is, and its
    # copies are written with the routines of GluonKernels.h instead: what
    # depends on the momenta only is computed once for all of them, and with a
    # coupling in the tag, instead of '-', they also make the four-gluon vertex,
    # from the antisymmetric tensors of the gluon currents they read.
    _GLUON_TAG = re.compile(r'\s*//\s*HRGLUON\s+(-|\S.*?)(?=\s*(?://|$))')
    GLUON_KIN = '_gk'           # the GluonKin of a block
    GLUON_X1N = '_x1n'          # the tensor part of the P1N_SCRATCH

    def gluon_tag(self, line):
        match = self._GLUON_TAG.search(line)
        return match.group(1) if match else None

    @staticmethod
    def gluon_makes_contact(tag):
        return tag != '-'

    @staticmethod
    def block_indent(guard):
        '''The indentation of a block of gluon copies, in a guard or not.'''
        return '      ' if guard is None else '        '

    @staticmethod
    def _gluon_leg(obj, i):
        '''(wavefunction, 'true' when it has a tensor, the tensor) of leg i.'''
        name = obj.args[i]
        slot = next(dep.x_slot for dep in obj.linkdag if dep.name == name)
        return (name, 'false', 'nullptr') if slot is None else \
               (name, 'true', 'x_sv[%d]' % slot)

    def _gluon_call(self, line):
        '''The access classes of a tagged call.'''
        return [access.strip() for access in
                re.search(r'<([^>]*)>', line).group(1).split(',')]

    def _gluon_kinematics(self, access, propagator, tag, one, two, coup3, contact):
        '''The declaration and the call that fill the GluonKin of a block.'''
        return ['  GluonKin %s;' % self.GLUON_KIN,
                '  gluon_kin<%s, %s, %s>( %s, %s, %s, %s, %s );'
                % (access, propagator, 'true' if contact else 'false', one, two,
                   coup3, tag if contact else 'nullptr', self.GLUON_KIN)]

    def render_gluon_current(self, line, wav):
        '''One copy of a gluon current: (what the copies of the call share, the
        copy). The coefficient of the vertex is a sign, and exchanging the two
        gluons gives it to the current and to its tensor alike.'''
        access = self._gluon_call(line)
        one, two = self._gluon_leg(wav, 0), self._gluon_leg(wav, 1)
        coup3, sign = wav.args[2:4]
        if sign == '-1.0':
            one, two = two, one
        contact = 'true' in (one[1], two[1])
        kinematics = self._gluon_kinematics(access[1], 'true', wav.gluon, one[0],
                                            two[0], coup3, contact)
        out = ('false', 'nullptr') if wav.x_slot is None else \
              ('true', 'x_sv[%d]' % wav.x_slot)
        return kinematics, (
            '        gluon_current<%s, %s, %s, %s>( %s, %s, %s, %s, %s, %s, %s );'
            % (access[0], one[1], two[1], out[0], self.GLUON_KIN,
               one[0], one[2], two[0], two[2], wav.name, out[1]))

    def _gluon_amplitudes(self, line, amps, plan, tag):
        '''The copies of a three-gluon amplitude, whole or as P1N groups (see
        render_amplitudes), in one block: they share the kinematics of the two
        legs that are not peeled. A rotation of the legs keeps the sign of the
        vertex, and an exchange absorbs a negative coefficient.'''
        access = self._gluon_call(line)
        peel, groups = plan if plan else (2, [amps])
        first, second = (peel + 1) % 3, (peel + 2) % 3
        coup3, sign = amps[0].args[3:5]
        if sign == '-1.0':
            first, second = second, first
        legs = [self._gluon_leg(amps[0], i) for i in (first, second, peel)]
        contact = 'true' in [leg[1] for leg in legs]
        flags = ', '.join(leg[1] for leg in legs)
        out = ['      {'] + ['      ' + text for text in self._gluon_kinematics(
            access[2], 'false', tag, legs[0][0], legs[1][0], coup3, contact)]
        for group in groups:
            if plan and len(group) >= self.GLUON_P1N_MIN_SHARING:
                out.extend(self._gluon_group(group, (first, second, peel), flags,
                                             access[0]))
                continue
            for amp in group:
                one, two, three = [self._gluon_leg(amp, i)
                                   for i in (first, second, peel)]
                out.append('        gluon_vertex<%s, %s, %s>( %s, %s, %s, %s, %s, '
                           '%s, %s, %s );'
                           % (access[0], access[1], flags, self.GLUON_KIN,
                              one[0], one[2], two[0], two[2], three[0], three[2],
                              amp.name))
                out.extend('  ' + text for text in self._amp_fold(amp))
        return out + ['      }']

    GLUON_P1N_MIN_SHARING = P1N_MIN_SHARING

    def _gluon_group(self, group, order, flags, w_access):
        '''A P1N group of three gluons (see _p1n_group): when the peeled leg
        carries a tensor, the six components that go with it are part of the
        product each member is.'''
        first, second, peel = order
        one, two = [self._gluon_leg(group[0], i) for i in (first, second)]
        slots = None
        lines = ['        {']
        if self._gluon_leg(group[0], peel)[1] == 'true':
            slots = [next(dep.x_slot for dep in amp.linkdag
                          if dep.name == amp.args[peel]) for amp in group]
            lines.append('          cxtype_amp_sv %s[6];' % self.GLUON_X1N)
        lines.append('          gluon_open<%s, %s>( %s, %s, %s, %s, %s, %s, %s );'
                     % (w_access, flags, self.GLUON_KIN, one[0], one[2], two[0],
                        two[2], self.P1N_SCRATCH,
                        'nullptr' if slots is None else self.GLUON_X1N))
        table = self._p1n_table(group, peel, '        ', w_access, (0, 1, 2, 3),
                                False, slots) if self.TABLES else None
        if table is not None:
            return lines + table + ['        }']
        lines.append('          const cxtype_amp_sv* _pt = %s::kernelAccessConst( %s.w );'
                     % (w_access, self.P1N_SCRATCH))
        for i, amp in enumerate(group):
            dot = ' + '.join('_pt[%d] * _pw[%d]' % (j, j) for j in range(4))
            if slots is not None:
                dot += ''.join(' + %s[%d] * x_sv[%d][%d]'
                               % (self.GLUON_X1N, j, slots[i], j) for j in range(6))
            lines.append('          { const cxtype_amp_sv* _pw = %s::kernelAccessConst('
                         ' %s.w );' % (w_access, amp.args[peel]))
            lines.append('            amp_sv[0] = %s; }' % dot)
            lines.extend('    ' + text for text in self._amp_fold(amp))
        return lines + ['        }']

    def render_internal(self, line, wav):
        '''One copy of an internal wavefunction: the call, without the //HRWF
        tag of a masked one (see internal_guard).'''
        match = self._WF_TAG.search(line)
        if match:
            line = line[:match.start()] + line[match.end():]
        return self.apply_args(line, [wav.args])

    def internal_guard(self, line):
        '''In a flavour-merged process a wavefunction that only some flavours
        need (flv= on its //HRWF tag, the OR of the masks of the amplitudes
        and wavefunctions it feeds) is guarded with their mask, as the plain
        calls guard it: the amplitudes that read it are skipped at the other
        flavours anyway, and without the guard the recycled block computed
        every wavefunction of the union at every flavour (d d~ > w+ s c~ of
        p p > w+ j j: 1.25x the time of its dedicated matrix element). One
        guard for all the copies of the call, as for an amplitude: one per
        copy would triple the statements the copies count for
        (hel_recycling_max, the chunk sizes).'''
        match = self._WF_TAG.search(line)
        if not match:
            return None
        mask = match.group(1)
        nwords = max(1, (len(mask) - 2 + 15) // 16)
        return self.flavour_guard(int(mask, 16), nwords)

    def copy_guard(self, mask, nwords):
        '''A copy of a wavefunction is guarded with the flavours its own
        consumers run for (HelicityRecycler.copy_masks), which can be fewer
        than the //HRWF mask of its call: that mask is the OR over the plain
        call's consumers at every helicity, and a copy is the call at one
        helicity of its legs. The copy of an external leg's helicity, or of
        an internal one built on it, that only a masked diagram reads was
        computed at every flavour (u c > u c of p p > j j: the leg-3
        helicity -1 copy, half of the 1.12x of its dedicated matrix element).'''
        return self.flavour_guard(mask, nwords)

    def render_external(self, line, wav):
        '''One copy of an external: the call, then -- under crossing -- the NSF
        blend that finishes it, told which helicity this copy is and which slot
        it was given.'''
        out = self.apply_args(line, [wav.args]).rstrip('\n')
        tail = self.externals.get(wav.mg - 1)
        if not tail:
            return out
        # set_name was given the wavefunction number, 1-based; the slots it
        # indexes are 0-based
        subs = {'hel': self.helicity_literal(wav.hel),
                'out': wav.numbers[0] - 1}
        return '\n'.join([out] + [Template(t).safe_substitute(subs)
                                   for t in tail])



class DAG:

    def __init__(self):
        self.all_wavs = []
        self.external_wavs = []
        self.internal_wavs = []
        # all_wavs holds every wavefunction ever built, dead ones included, and
        # grows to hundreds of thousands of entries at high multiplicity. Every
        # question ever asked of it is keyed on old_name, so bucket it: a linear
        # scan per HELAS line is quadratic in the file, and it was the second
        # cost centre of the whole recycling step after find_path.
        self.by_old_name = {}
        # The externals each wavefunction depends on, which is the ONLY thing
        # anyone ever wanted the graph for -- good_helicity asked it as
        # find_path(dep, ext) over every (dep, external) pair, i.e. a fresh DFS
        # per pair, 114 million of them on g g > 5g. It needs no search at all:
        # the edges recorded by store_wav go straight from a wavefunction to the
        # externals under it (that is what its caller passes as ext_deps, itself
        # already a transitive closure), and externals have no outgoing edges,
        # so the graph is two levels deep by construction and reachability is a
        # set membership. Verified against find_path over every top-level pair
        # of g g > g g g and g g > g g g g g: same answer everywhere, and no
        # path longer than two nodes exists.
        self.ext_closure = {}
        # Bit i of comb_masks[wav] is set when good_wav_combs[i] contains wav;
        # compat_masks[node] is the AND over its ext_closure, so "does some good
        # helicity combination cover this subtree" is one big-int test instead
        # of a rescan of the whole comb list. Rebuilt by set_good_wav_combs.
        self.comb_masks = {}
        self.compat_masks = {}
        self.full_mask = 0

    def store_wav(self, wav, ext_deps=[]):
        self.all_wavs.append(wav)
        nature = wav.nature
        if nature == 'external':
            self.external_wavs.append(wav)
            # An external is its own only external dependency: find_path(w, w)
            # returned the one-element path [w], which is truthy.
            self.ext_closure[wav] = frozenset((wav,))
        else:
            if nature == 'internal':
                self.internal_wavs.append(wav)
            self.ext_closure[wav] = frozenset(ext_deps)
        try:
            self.by_old_name[wav.old_name].append(wav)
        except KeyError:
            self.by_old_name[wav.old_name] = [wav]

    def dependencies(self, old_name):
        return list(self.by_old_name.get(old_name, ()))

    def kill_old(self, old_name):
        # Every wavefunction under this name dies at once, so the bucket can be
        # emptied rather than filtered later: dead wavefunctions are never
        # resurrected, and dependencies() would drop them anyway. The name stays
        # a key so old_names() keeps reporting it, exactly as the scan over
        # all_wavs (which also kept the dead entries) used to.
        bucket = self.by_old_name.get(old_name)
        if bucket:
            for wav in bucket:
                wav.dead = True
            del bucket[:]

    def old_names(self):
        '''The old names ever stored, live or dead. Callers only intersect it
        with a set, which leaves it untouched -- do not mutate the result.'''
        return self.by_old_name.keys()

    def set_good_wav_combs(self, good_wav_combs):
        '''Index the good external-wavefunction combinations as bitmasks. Called
        whenever External.get_gwc rebuilds them, which is what invalidates the
        cached per-node masks.'''
        self.comb_masks = comb_masks = {}
        self.compat_masks = {}
        for i, comb in enumerate(good_wav_combs):
            bit = 1 << i
            for wav in comb:
                comb_masks[wav] = comb_masks.get(wav, 0) | bit
        self.full_mask = (1 << len(good_wav_combs)) - 1

    def compat_mask(self, node):
        '''The combinations that cover every external under `node`. Zero when
        none does -- with no combinations at all that is every node, which is
        how the old "no comb was a superset" answer came out for an empty
        good_wav_combs.'''
        try:
            return self.compat_masks[node]
        except KeyError:
            pass
        mask = self.full_mask
        comb_masks = self.comb_masks
        for ext in self.ext_closure[node]:
            mask &= comb_masks.get(ext, 0)
            if not mask:
                break
        self.compat_masks[node] = mask
        return mask

    def __str__(self):
        return self.__repr__()

    def __repr__(self):
        branches = [(key, sorted(item, key=lambda w: w.name))
                    for key, item in self.ext_closure.items()
                    if item and key.nature != 'external']
        print_str = 'With new names:\n\t'
        print_str += '\n\t'.join([f'{key} : {item}' for key, item in branches])
        print_str += '\n\nWith old names:\n\t'
        print_str += '\n\t'.join([f'{key.old_name} : {[i.old_name for i in item]}' for key, item in branches])
        return print_str



class MathsObject:
    '''Abstract class for wavefunctions and Amplitudes'''

    # Store here which externals the last wav/amp depends on, so that get_obj
    # and get_number do not have to recompute what good_helicity just worked out.
    ext_deps = None

    # The language the calls being recycled are written in. Class level like
    # every other bit of state these classes share (good_hel, num_externals,
    # ...), and reset by HelicityRecycler.__init__ along with the rest.
    dialect = Dialect()

    def __init__(self, arguments, old_name, nature):
        self.args = arguments
        self.old_name = old_name
        self.nature = nature
        self.name = None
        self.dead = False
        self.nb_used = 0
        self.linkdag = []
        # (key, opening) of the block the copies of one guarded call share
        # (Dialect.internal_guard, HelicityRecycler.copy_masks), None outside one
        self.guard = None
        # the call this object is a copy of (HelicityRecycler.nb_guarded_calls)
        self.call = 0
        # the grouped flavours this object runs for (HelicityRecycler.copy_masks):
        # an amplitude's own mask, -1 (every bit set) for all of them
        self.flv = -1

    # A three-gluon vertex written with the routines of GluonKernels.h
    # (CppDialect.gluon_tag): what its tag says, None for any other call; the
    # slot of the antisymmetric tensor of a current that carries one; and the
    # call that computes what the copies of one call share (join_calls).
    gluon = None
    x_slot = None
    kinematics = None

    def set_name(self, *args):
        # what the name was made of, which is more than the name itself can
        # hold in a language whose amplitudes all share one scratch variable
        self.numbers = args
        out = self.dialect.output_position(self.args)
        self.args[out] = self.format_name(*args)
        self.name = self.args[out]

    def format_name(self, *nums):
        pass

    @classmethod
    def get_deps(cls, line, graph):
        old_args = cls.dialect.arguments(line)
        old_name = cls.dialect.output_name(old_args)
        matches = graph.old_names() & set([old.replace(' ','') for old in old_args])
        try:
            matches.remove(old_name)
        except KeyError:
            pass
        old_deps = old_args[0:len(matches)]

        # If we're overwriting a wav clear it from graph
        graph.kill_old(old_name)
        return [graph.dependencies(dep) for dep in old_deps]

    @classmethod
    def good_helicity(cls, wavs, graph, diag_number=None, all_hel=[], bad_hel_amp=[]):
        # The externals under this combination of dependencies: the union of the
        # closures the DAG already recorded, not a search per (dep, external)
        # pair. See DAG.ext_closure.
        closure = graph.ext_closure
        ext_deps = set()
        for dep in wavs:
            ext_deps |= closure[dep]
        cls.ext_deps = ext_deps
        # "Is ext_deps covered by some good combination" -- an AND of the
        # per-dependency masks, which is the same answer as testing every
        # combination for a superset (a combination covers the union exactly when
        # it covers each closure) but does not rescan the comb list, and reuses
        # the mask each dependency was given the first time it was seen.
        mask = graph.full_mask
        for dep in wavs:
            mask &= graph.compat_mask(dep)
            if not mask:
                break
        this_comb_good = bool(mask)

        if diag_number and this_comb_good and cls.ext_deps:

            helicity = dict([(a.get_id(), a.hel) for a in cls.ext_deps])
            this_hel = [helicity[i] for i in range(1, len(helicity)+1)]
            hel_number = 1 + External.all_hel_index[tuple(this_hel)]
            
            if (hel_number,diag_number) in bad_hel_amp:        
                this_comb_good = False
            

            
        return this_comb_good and cls.ext_deps

    @classmethod
    def get_new_args(cls, line, wavs):
        old_args = cls.dialect.arguments(line)
        # Work out if wavs corresponds to an allowed helicity combination
        this_args = copy(old_args)
        wav_names = [w.name for w in wavs]
        this_args[0:len(wavs)] = wav_names
        # This isnt maximally efficient
        # Could take the num from wavs that've been deleted in graph
        return this_args

    @staticmethod
    def get_number():
        pass

    @classmethod
    def get_obj(cls, line, wavs, graph, diag_num = None):
        old_name = cls.dialect.output_name(cls.dialect.arguments(line))
        new_args = cls.get_new_args(line, wavs)
        num = cls.get_number(wavs, graph)
        
        this_obj = cls.call_constructor(new_args, old_name, diag_num)
        this_obj.set_name(num, diag_num)
        if this_obj.nature != 'amplitude':
            graph.store_wav(this_obj, cls.ext_deps)
        return this_obj


    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name

class External(MathsObject):
    '''Class for storing external wavefunctions'''

    good_hel = []
    nhel_lines = ''
    num_externals = 0
    # Could get this from dag but I'm worried about preserving order
    wavs_same_leg = {}
    good_wav_combs = []
    max_wav_num = 0
    # helicity tuple -> its row in the original NHEL table, filled by
    # HelicityRecycler.set_helicity_table once that table is complete
    all_hel_index = {}

    def __init__(self, arguments, old_name, hel):
        super().__init__(arguments, old_name, 'external')
        self.hel = int(hel)
        self.mg = self.dialect.external_leg(arguments)
        self.hel_ranges = []
        self.raise_num()

    @classmethod
    def raise_num(cls):
        cls.num_externals += 1

    @classmethod
    def generate_wavfuncs(cls, line, graph):
        # If graph is passed in Internal it should be done here to so
        # we can set names
        dialect = cls.dialect
        old_args = dialect.arguments(line)
        old_name = dialect.output_name(old_args)
        graph.kill_old(old_name)

        hel_leg = dialect.external_helicity_leg(old_args)
        if hel_leg is not None:
            ext_num = hel_leg - 1
            new_hels = sorted(list(External.hel_ranges[ext_num]), reverse=True)
        else:
            # Spinor must be a scalar so give it hel = 0
            ext_num = dialect.external_leg(old_args) - 1
            new_hels = [0]

        new_wavfuncs = []
        for hel in new_hels:

            this_args = dialect.set_external_helicity(copy(old_args), hel)

            this_wavfunc = External(this_args, old_name, hel)
            this_wavfunc.set_name(len(graph.external_wavs) + len(graph.internal_wavs) +1)

            graph.store_wav(this_wavfunc)
            new_wavfuncs.append(this_wavfunc)
        if ext_num in cls.wavs_same_leg:
            cls.wavs_same_leg[ext_num] += new_wavfuncs
        else:
            cls.wavs_same_leg[ext_num] = new_wavfuncs
        
        cls.max_wav_num = max( cls.max_wav_num, len(graph.external_wavs) + len(graph.internal_wavs))
        return new_wavfuncs

    @classmethod
    def get_gwc(cls):
        num_combs = len(cls.good_hel)
        gwc_old = [[] for x in range(num_combs)]
        gwc=[]
        for n, comb in enumerate(cls.good_hel):
            sols = [[]]
            for leg, wavs in cls.wavs_same_leg.items():
                valid = []
                for wav in wavs:
                    if comb[leg] == wav.hel:
                        valid.append(wav)
                        gwc_old[n].append(wav)
                if len(valid) == 1:
                    for sol in sols:
                        sol.append(valid[0])
                else:
                    tmp = []
                    for w in valid:
                        for sol in sols:
                            tmp2 = list(sol)
                            tmp2.append(w)
                            tmp.append(tmp2)
                    sols = tmp
            gwc += sols

        cls.good_wav_combs = gwc

    def format_name(self, *nums):
        return self.dialect.wavefunction_name(nums[0])

    def get_id(self):
        """ return the id of the particle under consideration """

        try:
           return self.id
        except:
            self.id = self.mg
            return self.id
        
        

class Internal(MathsObject):
    '''Class for storing internal wavefunctions'''

    max_wav_num = 0
    num_internals = 0

    @classmethod
    def raise_num(cls):
        cls.num_internals += 1

    @classmethod
    def generate_wavfuncs(cls, line, graph):
        deps = cls.get_deps(line, graph)
        new_wavfuncs = [ cls.get_obj(line, wavs, graph) 
                         for wavs in product(*deps) 
                         if cls.good_helicity(wavs, graph) ]

        return new_wavfuncs


    # There must be a better way
    @classmethod
    def call_constructor(cls, new_args, old_name, diag_num):
        return Internal(new_args, old_name)

    @classmethod
    def get_number(cls, *args):
        num = External.num_externals + Internal.num_internals + 1
        if cls.max_wav_num < num:
            cls.max_wav_num = num
        return num

    def __init__(self, arguments, old_name):
        super().__init__(arguments, old_name, 'internal')
        self.raise_num()


    def format_name(self, *nums):
        return self.dialect.wavefunction_name(nums[0])

class Amplitude(MathsObject):
    '''Class for storing Amplitudes'''

    max_amp_num = 0

    def __init__(self, arguments, old_name, diag_num):
        self.diag_num = diag_num
        super().__init__(arguments, old_name, 'amplitude')


    def format_name(self, *nums):
        return self.dialect.amplitude_name(nums[0], nums[1])

    @classmethod
    def generate_amps(cls, line, graph, all_hel=None, all_bad_hel=[]):
        args = cls.dialect.arguments(line)
        diag_num = cls.dialect.amplitude_diagram(line, args)

        deps = cls.get_deps(line, graph)

        new_amps = [cls.get_obj(line, wavs, graph, diag_num) 
                        for wavs in product(*deps) 
                        if cls.good_helicity(wavs, graph, diag_num, all_hel,all_bad_hel)]

        return new_amps

    @classmethod
    def call_constructor(cls, new_args, old_name, diag_num):
        return Amplitude(new_args, old_name, diag_num)

    @classmethod
    def get_number(cls, *args):
        wavs, graph = args
        amp_num = -1
        exts = graph.external_wavs        
        hel_amp = tuple([w.hel for w in sorted(cls.ext_deps, key=lambda x: x.mg)])
        amp_num  = External.map_hel[hel_amp] +1 # Offset because Fortran counts from 1

        if cls.max_amp_num < amp_num:
            cls.max_amp_num = amp_num 
        return amp_num  

class HelicityRecycler():
    '''Class for recycling helicity'''

    def __init__(self, good_elements, bad_amps=[], bad_amps_perhel=[], gauge='U',
                 dialect=None):

        # The language of the calls being recycled. Shared with the objects
        # through the class attribute they all inherit, like the rest of the
        # per-run state reset just below.
        self.dialect = dialect if dialect is not None else Dialect()
        MathsObject.dialect = self.dialect

        External.good_hel = []
        External.nhel_lines = ''
        External.num_externals = 0
        External.wavs_same_leg = {}
        External.good_wav_combs = []
        External.all_hel_index = {}
        # read back as NWAVEFUNCS: without the reset a P directory recycled
        # after a bigger one in the same process inherits its array size
        External.max_wav_num = 0

        Internal.max_wav_num = 0
        Internal.num_internals = 0

        Amplitude.max_amp_num = 0
        # the wavefunction calls read so far, which tells the guard blocks of
        # two of them apart (unfold_helicities, copy_masks, join_calls)
        self.nb_guarded_calls = 0
        # the 64-bit words of the widest amplitude flavour mask (copy_masks)
        self.flv_words = 1
        self.last_category = None
        self.good_elements = good_elements
        # Only ever asked "is it in there": sets, not the lists the callers
        # hand in. good_helicity asks bad_amps_perhel once per unfolded copy of
        # every amplitude -- hundreds of thousands of times against 12612 dead
        # (helicity, amplitude) pairs for g g > g g g g in the axial gauge.
        self.bad_amps = set(bad_amps)
        self.bad_amps_perhel = set(map(tuple, bad_amps_perhel))

        # Default file names
        self.input_file = 'matrix_orig.f'
        self.output_file = 'matrix_orig.f'
        self.template_file = 'template_matrix.f'
        
        self.template_dict = {}
        #initialise everything as for zero matrix element
        self.template_dict['helicity_lines'] = '\n'
        self.template_dict['helas_calls'] = []
        self.template_dict['jamp_lines'] = '\n'
        self.template_dict['amp2_lines'] = '\n'
        self.template_dict['ncomb'] = '0'
        self.template_dict['nwavefuncs'] = '0'
        self.template_dict['ngluonx'] = '0'
        # C-parity de-duplication: fortran that copies a dropped C-partner's
        # |M|^2 back from its representative (TS(flip)=TS(rep)). Empty unless
        # gen_ximprove supplies C-symmetric pairs: it keeps the partner's
        # helicity row but adds all its amplitudes to bad_amps_perhel, so their
        # HELAS calls are never generated and only the representatives are
        # computed. The indices here are the optim's re-numbered helicities.
        self.template_dict['csym_reuse'] = '\n'
        # The other half of that de-duplication, used by the standalone driver:
        # marks each dropped partner's helicity row dead so the color stage
        # skips it instead of summing colors over a row of zeros. Empty (every
        # row live) unless the same pairs are supplied.
        self.template_dict['csym_dead'] = '\n'
        # Optional IF/ENDIF around the JAMP2 (colour-flow) accumulation of the
        # helicity loop, so a config can contribute to the |M|^2 sum without
        # contributing to the colour weights. Empty -- every kept config feeds
        # them, as it always did -- unless shared_rows (see amp2_blocks).
        self.template_dict['dead_row_if'] = '\n'
        self.template_dict['dead_row_endif'] = '\n'
        # Set by gen_ximprove when it recycles a matrix element SHARED by a
        # crossing: its config set is the union over every member of the
        # class, so it holds configs that are dead for the caller at hand,
        # and those still have non-zero individual diagrams and JAMPs. See
        # amp2_blocks and gen_ximprove.gensym.get_helicity.
        self.shared_rows = False
        # The AMP2 (multi-channel) lines again, but always reading AMP(K,i)
        # in place: the cut pass of amp2_blocks runs after the gathered loop.
        self.amp2_lines_inplace = '\n'

        self.dag = DAG()

        self.diag_num = 1
        self.got_gwc = False

        self.procedure_name = self.input_file.split('.')[0].upper()
        self.procedure_kind = 'FUNCTION'

        self.old_out_name = ''
        self.loop_var = 'K'
        # The color stage reads AMP in place, over a plain loop on the helicity
        # rows -- what it always did. set_gather_lines replaces that with the
        # gathered form where it pays; anything that does not go through it
        # (another caller, the zero matrix element) keeps what is set here.
        #
        # The two loop holes sit inside a literal DO/ENDDO pair in the template
        # so that the exporter's fortran writer still sees the helicity loop and
        # indents its body: hr_gather_open is what follows the DO, and
        # hr_gather_close what follows the ENDDO's comment marker.
        self.amp_gather = False
        self.template_dict['hr_gather_decl'] = ''
        self.template_dict['hr_gather_open'] = '%s = 1, NCOMB' % self.loop_var
        self.template_dict['hr_gather_close'] = self.loop_var

        self.all_hel = []
        self.hel_filt = True
        self.gauge = gauge
        # statements per matrix<i>_optimamp<k>.f; 0 keeps the unrolled sequence
        # inline in matrix<i>_optim.f as it always was
        self.amp_chunk_size = AMP_CHUNK_SIZE_DEFAULT
        # rows gathered at a time, and the size of AMP the gather starts paying
        # at; see set_gather_lines
        self.gather_block = GATHER_BLOCK
        self.gather_min_bytes = GATHER_MIN_BYTES

    def set_input(self, file):
        if 'born_matrix' in file:
            print('HelicityRecycler is currently '
                  f'unable to handle {file}')
            exit(1)
        self.procedure_name = file.split('.')[0].upper()
        self.procedure_kind = 'FUNCTION'
        self.input_file = file
        # a dialect that owns blocks of the source reads them now, before the
        # single streaming pass that has to skip them
        if hasattr(self.dialect, 'read_folds'):
            self.dialect.read_folds(file)

    def set_output(self, file):
        self.output_file = file
        if os.path.islink(self.output_file):
            os.remove(self.output_file)

    def set_template(self, file):
        self.template_file = file

    def function_call(self, line):
        # Check a function is called at all
        function = self.dialect.called_function(line)
        if not function:
            return None

        # Now check for external spinor
        if function.upper() in self.dialect.external_routines:
            return 'external'

        # Now check for internal
        # Wont find a internal when no externals have been found...
        # ... I assume
        if not self.dag.external_wavs:
            return None

        return 'amplitude' if self.dialect.is_amplitude(function) else 'internal'

    # string manipulation

    # Contiguous per-row copy of AMP the color flows read from when the stage
    # gathers, and the index of the row inside the gathered block. Both are
    # declared by set_gather_lines below and only ever appear together.
    AMP_GATHER = 'AMPK'
    GATHER_LANE = 'HRL'

    def add_amp_index(self, matchobj):
        # The recycled AMP is helicity major -- that is the layout the rewritten
        # helas block WRITES, one CombineAmp filling one amplitude for a whole
        # set of rows at once -- so a read of row K is AMP(K,i). Where the stage
        # gathers, the row has already been copied out contiguously and the read
        # becomes AMPK(i,HRL) instead.
        args = matchobj.group()[len('AMP('):-1]
        if self.amp_gather:
            return '%s(%s,%s)' % (self.AMP_GATHER, args, self.GATHER_LANE)
        return 'AMP( %s,%s)' % (self.loop_var, args)

    def add_indices(self, line, inplace=False):
        '''Point the amplitude reads at the gathered row (or, with inplace, at
           row K of AMP itself) and update the name of the output variable.'''
        if inplace:
            gather, self.amp_gather = self.amp_gather, False
            try:
                return self.add_indices(line)
            finally:
                self.amp_gather = gather
        # The character in front is looked at rather than eaten, so that an
        # AMP( opening the statement is indexed too -- which is what a line
        # like "AMP(31) = AMP(31) + AMP(1)" needs. One level of brackets is
        # allowed inside the argument: with the color flow definitions emitted
        # as operand tables the index is itself a table lookup.
        new_line = re.sub(r'(?<![A-Za-z0-9_])AMP\((?:[^()]|\([^()]*\))*\)',
                          self.add_amp_index, line)
        new_line = re.sub(r'MATRIX\d+', 'TS(K)', new_line)
        return new_line

    def jamp_finished(self, line):
        # indent_end = re.compile(fr'{self.jamp_indent}END\W')
        # m = indent_end.match(line)
        # if m:
        #     return True
        return 'init_mode' in line.lower() 
        #if f'{self.old_out_name}=0.D0' in line.replace(' ', ''):
        #    return True
        #return False

    def get_old_name(self, line):
        if f'{self.procedure_kind} {self.procedure_name}' in line:
            if 'SUBROUTINE' == self.procedure_kind:
                self.old_out_name = self.dialect.arguments(line)[-1]
            if 'FUNCTION' == self.procedure_kind:
                self.old_out_name = line.split('(')[0].split()[-1]

    def get_amp_stuff(self, line_num, line):

        if 'diagram number' in line:
            self.amp_calc_started = True
        # Check if the calculation of this diagram is finished
        if ('AMP' not in self.dialect.arguments(line)[-1]
                and self.amp_calc_started and list(line)[0] != 'C'):
            # Check if the calculation of all diagrams is finished
            if self.function_call(line) not in ['external',
                                                'internal',
                                                'amplitude']:
                self.jamp_started = True
            self.amp_calc_started = False
        if self.jamp_started:
            self.get_jamp_lines(line)
        if self.in_amp2:
            self.get_amp2_lines(line)
        if self.find_amp2 and line.startswith('      ENDDO'):
            self.in_amp2 = True
            self.find_amp2 = False

    def get_jamp_lines(self, line):
        if self.jamp_finished(line):
            self.jamp_started = False
            self.find_amp2 = True
        elif not line.isspace():
            self.template_dict['jamp_lines'] += f'{line[0:6]}  {self.add_indices(line[6:])}'

    def get_amp2_lines(self, line):
        if line.startswith('      DO I = 1, NCOLOR'):
            self.in_amp2 = False
        elif not line.isspace() and 'DENOM' not in line:
            self.template_dict['amp2_lines'] += f'{line[0:6]}  {self.add_indices(line[6:])}'
            self.amp2_lines_inplace += \
                f'{line[0:6]}      {self.add_indices(line[6:], inplace=True)}'

    def prepare_bools(self):
        self.amp_calc_started = False
        self.jamp_started = False
        self.find_amp2 = False
        self.in_amp2 = False
        self.nhel_started = False

    def unfold_helicities(self, line, nature):



        #print('deps',line, deps)
        if nature not in  ['external', 'internal', 'amplitude']:
            raise Exception('wrong unfolding')
        
        if nature == 'external':
            new_objs = External.generate_wavfuncs(line, self.dag)
            self.nb_guarded_calls += 1
            for obj in new_objs:
                obj.line = self.dialect.render_external(line, obj)
                obj.call = self.nb_guarded_calls
        else:
            deps = Amplitude.get_deps(line, self.dag)
            name2dep = dict([(d.name,d) for d in sum(deps,[])])
            
            
        if nature == 'internal':
            new_objs = Internal.generate_wavfuncs(line, self.dag)
            opening = self.dialect.internal_guard(line)
            # keyed by the call too: two neighbouring calls with the same mask
            # keep a block each, so that a block stays as small as the copies
            # of one call and the chunker (which only cuts outside a block)
            # can still cut between them
            self.nb_guarded_calls += 1
            guard = (self.nb_guarded_calls, opening) if opening else None
            gluon = self.dialect.gluon_tag(line)
            for obj in new_objs:
                # a gluon current is written once it is known who reads it
                # (render_gluon_calls)
                obj.line = self.dialect.render_internal(line, obj) \
                           if gluon is None else line
                obj.gluon = gluon
                obj.guard = guard
                obj.call = self.nb_guarded_calls
                obj.linkdag = []
                for name in obj.args:
                    if name in name2dep:
                        name2dep[name].nb_used +=1
                        obj.linkdag.append(name2dep[name])
                
        if nature == 'amplitude':
            args = self.dialect.arguments(line)
            nb_diag = str(self.dialect.amplitude_diagram(line, args))
            if nb_diag not in self.bad_amps:
                new_objs = Amplitude.generate_amps(line, self.dag, self.all_hel, self.bad_amps_perhel)
                gluon = self.dialect.gluon_tag(line)
                out_line = self.apply_amps(line, new_objs) \
                           if gluon is None else line
                mask = self.dialect.amplitude_flavour_mask(line)
                if mask is not None:
                    self.flv_words = max(self.flv_words,
                                         self.dialect.amplitude_flavour_words(line))
                    for obj in new_objs:
                        obj.flv = mask
                for i,obj in enumerate(new_objs):
                    obj.gluon = gluon
                    if i == 0: 
                        obj.line = out_line
                        obj.nb_used = 1
                        if gluon is not None:
                            obj.copies = new_objs
                    else:
                        obj.line = ''
                        obj.nb_used = 1
                    obj.linkdag = []
                    for name in obj.args:
                        if name in name2dep:
                            name2dep[name].nb_used +=1
                            obj.linkdag.append(name2dep[name])
            else:
                return ''

          
        return new_objs
        #return f'{line}\n' if nature == 'external' else line

    def apply_amps(self, line, new_objs):
        return self.dialect.render_amplitudes(line, new_objs, self.gauge,
                                             self.amp_splt)

    def get_gwc(self, line, category):

        #self.last_category = 
        if category not in ['external', 'internal', 'amplitude']:
            return
        if self.last_category != 'external':
            self.last_category = category
            return

        External.get_gwc()
        # The only place the combinations change, so the only place the DAG's
        # bitmask index has to be rebuilt.
        self.dag.set_good_wav_combs(External.good_wav_combs)
        self.last_category = category

    def get_good_hel(self, line):
        if 'DATA (NHEL' in line:
            self.nhel_started = True
            this_hel = [int(hel) for hel in line.split('/')[1].split(',')]
            self.all_hel.append(tuple(this_hel))
        elif self.nhel_started:
            self.nhel_started = False
            self.set_helicity_table()

    def set_helicity_table(self, all_hel=None):
        '''Work out, from the full helicity table, which rows survive the
        good-helicity filter and what each external leg's helicities then range
        over. A backend whose table does not come from the source being read
        (there is no DATA (NHEL to parse in C++) hands it in here instead.'''
        if all_hel is not None:
            self.all_hel = [tuple(hel) for hel in all_hel]

        # the value is the 1-based id of the helicity in the original
        # NHEL table: SMATRIX returns it (NHEL(0,I)) as the selected
        # helicity, which get_nhel then reads back for the LHE spin column
        if self.hel_filt:
            hel_ids = [int(i) for i in self.good_elements]
        else:
            hel_ids = range(1, len(self.all_hel)+1)
        External.good_hel = dict([(self.all_hel[i-1], i) for i in hel_ids])

        External.map_hel=dict([(hel,i) for i,hel in  enumerate(External.good_hel)])
        # good_helicity needs the position of a helicity tuple in the FULL
        # table (not the filtered one map_hel indexes) once per amplitude it
        # unfolds; that was a scan of the 128-row table 811 000 times over
        # g g > g g g g g.
        External.all_hel_index = dict([(hel,i) for i,hel in enumerate(self.all_hel)])
        External.hel_ranges = [set() for hel in next(iter(External.good_hel))]
        for comb in External.good_hel:
            for i, hel in enumerate(comb):
                External.hel_ranges[i].add(hel)

        self.counter = 0
        nhel_array = [self.nhel_string(hel)
                      for hel in External.good_hel]
        nhel_lines = '\n'.join(nhel_array)
        self.template_dict['helicity_lines'] += nhel_lines

        self.template_dict['ncomb'] = len(External.good_hel)

    def nhel_string(self, hel_comb):
        old_id = External.good_hel[hel_comb]
        self.counter += 1
        return self.dialect.helicity_row(self.counter, old_id, hel_comb)

    def read_orig(self):

        # The HELAS call sequence may live in matrix<i>_origamp<k>.f rather than
        # inline; splice_amp_chunks puts those lines back where they were.
        input_file = splice_amp_chunks(self.input_file)

        self.prepare_bools()

        lookahead = self.dialect.needs_lookahead
        for line_num, line in tqdm(enumerate(input_file), total=get_num_lines(self.input_file)):
            if lookahead and line_num == 0:
                line_cache = line
                continue

            if '!SKIP' in line:
                continue

            if self.dialect.skip_line(line):
                continue

            if lookahead:
                if self.dialect.is_continuation(line):
                    line_cache = self.dialect.join_continuation(line_cache, line)
                    continue
                line, line_cache = line_cache, line

            if self.dialect.fortran_blocks:
                self.get_old_name(line)
                self.get_good_hel(line)
                self.get_amp_stuff(line_num, line)
            call_type = self.function_call(line)
            self.get_gwc(line, call_type)


            if call_type in ['external', 'internal', 'amplitude']:
                self.template_dict['helas_calls'] += self.unfold_helicities(
                    line, call_type)

        self.template_dict['nwavefuncs'] = max(External.num_externals, Internal.max_wav_num, External.max_wav_num)
        # filter out uselless call
        for i in range(len(self.template_dict['helas_calls'])-1,-1,-1):
            obj = self.template_dict['helas_calls'][i]
            if obj.nb_used == 0:
                obj.line = ''
                for dep in obj.linkdag:
                    dep.nb_used -= 1

        
        
        self.render_gluon_calls(self.template_dict['helas_calls'])
        self.copy_masks(self.template_dict['helas_calls'])
        self.template_dict['helas_calls'] = self.join_calls(
            self.template_dict['helas_calls'])

    def render_gluon_calls(self, objs):
        '''Write the copies of the three-gluon vertices (MathsObject.gluon). A
        current made by one of them that another one reads carries its
        antisymmetric tensor when they also make the four-gluon vertex, and
        gets a slot of its own for it, in the order the currents are made.'''
        gluons = [obj for obj in objs if obj.gluon is not None and obj.nb_used > 0]
        read = set()
        for obj in gluons:
            if self.dialect.gluon_makes_contact(obj.gluon):
                read.update(id(dep) for dep in obj.linkdag)
        nx = 0
        for obj in gluons:
            if obj.nature == 'internal' and id(obj) in read:
                obj.x_slot = nx
                nx += 1
        self.template_dict['ngluonx'] = nx
        for obj in gluons:
            if obj.nature == 'internal':
                obj.kinematics, obj.line = self.dialect.render_gluon_current(
                    obj.line, obj)
            elif obj.line:
                obj.line = self.apply_amps(obj.line, obj.copies)

    def copy_masks(self, objs):
        '''Guard every wavefunction copy with the grouped flavours that read it.
        A copy runs for the OR of what its consumers run for: an amplitude for
        its own mask (all flavours when untagged), a wavefunction for what this
        pass gives it. objs is in call order, so a consumer comes after what it
        reads and one backward pass is enough, over the copies the pruning
        above kept. The copies of one call that need the same flavours share a
        block (key: the call and the mask), as in join_calls. A copy needed at
        every flavour an amplitude has keeps the guard of its call, if any: the
        recycler does not know the number of flavours, and a flavour no
        amplitude has is a vanishing matrix element anyway.'''
        every = 0
        for obj in objs:
            if obj.nature != 'amplitude':
                obj.flv = 0
            elif obj.nb_used > 0:
                every |= obj.flv
        for obj in reversed(objs):
            if obj.nb_used <= 0:
                continue
            for dep in obj.linkdag:
                dep.flv |= obj.flv
        for obj in objs:
            if obj.nature == 'amplitude' or obj.nb_used <= 0 or not obj.flv \
                    or obj.flv & every == every:
                continue
            opening = self.dialect.copy_guard(obj.flv, self.flv_words)
            if opening is not None:
                obj.guard = ((obj.call, obj.flv), opening)

    def join_calls(self, objs):
        '''The text of the recycled calls, the pruned ones left out. The
        copies of one guarded internal call (obj.guard, see
        Dialect.internal_guard) are next to each other and go in one block,
        opened once before the first copy that survived and closed after the
        last: a call none of whose copies survived leaves no empty block.'''
        comment = self.dialect.comment
        out, guard, indent = [], None, ''
        shared = None       # the call whose copies are being written in a block
        for obj in objs:
            if not (obj.nb_used > 0 and obj.line):
                continue
            wanted = obj.call if obj.kinematics else None
            if shared is not None and (obj.guard != guard or wanted != shared):
                out.append('%s}' % self.dialect.block_indent(guard))
                shared = None
            if obj.guard != guard:
                if guard is not None:
                    out.append('%s}' % indent)
                guard = obj.guard
                if guard is not None:
                    indent = re.match(r'\s*', obj.line).group(0) \
                             if wanted is None else self.dialect.block_indent(None)
                    out.append(indent + guard[1])
            if wanted is not None and shared is None:
                # what the copies of this call share is computed once for them
                shared = wanted
                out.extend(self.dialect.block_indent(guard) + part
                           for part in ['{'] + obj.kinematics)
            text = '%s %s' % (obj.line.rstrip(), comment('count %d' % obj.nb_used))
            if guard is not None:
                # an external under crossing is the call and its NSF blend
                text = '\n'.join('  ' + part for part in text.split('\n'))
            out.append(text)
        if shared is not None:
            out.append('%s}' % self.dialect.block_indent(guard))
        if guard is not None:
            out.append('%s}' % indent)
        return '\n'.join(out)

    def amp2_blocks(self):
        """The madevent driver's AMP2 (multi-channel weight) accumulation.

        By default every kept config feeds AMP2 inside the helicity loop, as it
        always did. A matrix element shared by a crossing (shared_rows) holds
        the union of the good configs of every caller, so for the caller at
        hand some configs are rounding zeros of a cancellation between
        diagrams that are themselves not small: summed into AMP2 they would
        skew the single-diagram channel weights away from those of the
        uncrossed output, which never keeps such configs. There AMP2 is
        filled in a second pass, from the configs above the good-helicity cut
        of this very point (|TS| > LIMHEL x sum|TS| / NCOMB, the cut the
        filter is trained with). The JAMP2 colour weights keep the exact-zero
        gate of dead_row_if: they are built from the JAMPs, which are left at
        the same rounding as the |M|^2 they cancel to, not from the diagrams.
        """

        amp2 = self.template_dict['amp2_lines']
        if not self.shared_rows:
            return {'amp2_row_lines': 'if(sde_strat.eq.1) then%s\n'
                                      '        endif' % amp2,
                    'amp2_cut_lines': '\n',
                    'dead_row_decl': '\n'}
        k = self.loop_var
        cut = '\n'.join([
            '',
            'C     A config dead for this caller cancels between non-small',
            'C     diagrams: keep it out of the channel weights.',
            '      IF (SDE_STRAT.EQ.1) THEN',
            '        TSSUM = 0D0',
            '        DO %s = 1, NCOMB' % k,
            '          TSSUM = TSSUM + DABS(TS(%s))' % k,
            '        ENDDO',
            '        DO %s = 1, NCOMB' % k,
            '          IF (DABS(TS(%s)).GT.TSSUM*LIMHEL/NCOMB) THEN' % k,
            self.amp2_lines_inplace.rstrip('\n'),
            '          ENDIF',
            '        ENDDO',
            '      ENDIF'])
        return {'dead_row_if': 'IF (TS(%s).NE.0D0) THEN' % k,
                'dead_row_endif': 'ENDIF',
                'amp2_row_lines': '\n',
                'amp2_cut_lines': cut,
                'dead_row_decl': '\n'.join([
                    'DOUBLE PRECISION TSSUM, LIMHEL',
                    '      COMMON/TO_LIMHEL/LIMHEL'])}

    def read_template(self):
        template_dict = dict(self.template_dict)
        template_dict.update(self.amp2_blocks())
        out_file = open(self.output_file, 'w+')
        with open(self.template_file, 'r') as file:
            for line in file:
                s = Template(line)
                line = s.safe_substitute(template_dict)
                line = '\n'.join([self.dialect.wrap(sub_lines)
                                  for sub_lines in line.split('\n')])
                out_file.write(line)
        out_file.close()

    def amp_chunk_paths(self):
        """(chunk template, chunk file stem) for this matrix element, or None
        when the exporter did not write a chunk template for it."""

        if not self.output_file.endswith('_optim.f'):
            return None
        template_file = '%s_ampchunk.f' % self.template_file[:-len('.f')]
        if not os.path.exists(template_file):
            return None
        return template_file, self.output_file[:-len('_optim.f')]

    def write_amp_chunks(self):
        """Move the unrolled HELAS call sequence out of matrix<i>_optim.f and
        into matrix<i>_optimamp<k>.f, one subroutine per amp_chunk_size
        statements, leaving the calls to them behind.

        That sequence is essentially the whole recycled matrix element at high
        multiplicity, and as one basic block inside one routine it is what
        makes the file uncompilable; split up it also gets to be compiled
        apart from -- and at a lower optimisation level than -- the JAMP and
        colour blocks, which are the only part -O has anything to do on.

        Returns the number of chunk files written; 0 leaves the sequence inline
        and matrix<i>_optim.f exactly as it was before.
        """

        paths = self.amp_chunk_paths()
        if not paths:
            return 0
        template_file, stem = paths
        # a shorter sequence than last time must not leave live orphans behind
        for stale in glob.glob('%s_optimamp*.f' % stem):
            os.remove(stale)

        lines = self.template_dict['helas_calls'].split('\n')
        if self.amp_chunk_size <= 0 or len(lines) <= self.amp_chunk_size:
            return 0
        chunks = chunk_statements(lines, self.amp_chunk_size)
        if len(chunks) < 2:
            return 0

        template = open(template_file).read()
        name, args = get_subroutine_signature(template)
        # the leading blank puts the comments below in column 1: the template
        # hole itself is indented, and a comment marker has to start the line
        driver = ['',
                  'C     The unrolled HELAS call sequence lives in '
                  '%s_optimamp<k>.f,' % os.path.basename(stem),
                  'C     one subroutine per %d statements.' % self.amp_chunk_size]
        for i, chunk in enumerate(chunks):
            chunk_dict = dict(self.template_dict)
            chunk_dict['chunk_id'] = str(i + 1)
            # the template hole is indented; the leading newline keeps the
            # first call of the slice in the same columns as all the others,
            # which a long one would otherwise be split out of
            chunk_dict['helas_calls'] = '\n' + '\n'.join(chunk)
            text = Template(template).safe_substitute(chunk_dict)
            text = '\n'.join([do_multiline(sub) for sub in text.split('\n')])
            with open('%s_optimamp%d.f' % (stem, i + 1), 'w') as chunk_file:
                chunk_file.write(text)
            driver.append('      CALL %s(%s)'
                          % (Template(name).safe_substitute(chunk_id=i + 1),
                             args))
        self.template_dict['helas_calls'] = '\n'.join(driver)
        return len(chunks)

    def write_zero_matrix_element(self):
        paths = self.amp_chunk_paths()
        if paths:
            for stale in glob.glob('%s_optimamp*.f' % paths[1]):
                os.remove(stale)
        try:
      	    os.remove(self.output_file)
        except Exception:
            pass
        input_file = self.output_file.replace("_optim.f", "_orig.f")
        os.symlink(input_file, self.output_file)


    _NGRAPHS_RE = re.compile(r'^\s*PARAMETER\s*\(\s*NGRAPHS\s*=\s*(\d+)\s*\)',
                             re.IGNORECASE)

    def template_ngraphs(self):
        """NGRAPHS of the driver template, or 0 when it does not say.

        The exporter fills it in, so it is there before anything is parsed --
        which is what the gather decision below needs, since the color flow
        lines are rewritten as they are read."""

        try:
            with open(self.template_file) as fsock:
                for line in fsock:
                    found = self._NGRAPHS_RE.match(line)
                    if found:
                        return int(found.group(1))
        except IOError:
            pass
        return 0

    def set_gather_lines(self):
        """Decide how the color stage reads the amplitudes, and fill the holes
        of the driver template that say so.

        AMP is helicity major -- that is the layout the rewritten helas block
        WRITES, one CombineAmp filling one amplitude for a whole set of rows at
        once, so a column of AMP is what it produces. Reading a row back out of
        it walks NGRAPHS entries that are NCOMB apart, i.e. one cache line per
        amplitude, where the unrecycled matrix element reads AMP contiguously.

        The cure is to copy the row into a contiguous buffer first, NHRBLK rows
        at a time so that the copy itself reads whole lines. But the rows that
        share a line are also visited within NHRBLK iterations of each other, so
        below a certain size the hardware already gets that reuse for free and
        the copy is a second pass over AMP for nothing. Hence the size gate, see
        GATHER_MIN_BYTES: most madevent processes are below it and keep the very
        loop the template has always carried, unchanged."""

        ngraphs = self.template_ngraphs()
        ncomb = len(self.good_elements)
        self.amp_gather = bool(ngraphs) and \
            ngraphs * ncomb * 16 >= self.gather_min_bytes
        if not self.amp_gather:
            return

        buf, lane = self.AMP_GATHER, self.GATHER_LANE
        # Each block continues a line the template already indented, so its
        # first entry carries no indentation of its own.
        self.template_dict['hr_gather_decl'] = '\n'.join([
            'INTEGER NHRBLK',
            '      PARAMETER (NHRBLK=%d)' % self.gather_block,
            '      INTEGER KB, HRNL, %s' % lane,
            # One lane per gathered row, and a lane is contiguous (fortran is
            # column major). Deliberately NOT saved: it has to follow the same
            # storage class as AMP, which is a plain local. SMATRIX1_MULTI
            # carries an !$OMP PARALLEL over the matrix element and the link
            # line already passes -fopenmp; the day FFLAGS does too, gfortran
            # makes the locals automatic and thread private -- and an explicit
            # SAVE would be the one thing left shared between the threads.
            '      COMPLEX*16 %s(NGRAPHS,NHRBLK)' % buf])
        # The template's own DO opens the block loop; the row loop is nested
        # inside it and K, which every rewritten line still uses, becomes the
        # row of the block being read rather than a loop variable.
        self.template_dict['hr_gather_open'] = '\n'.join([
            'KB = 1, NCOMB, NHRBLK',
            '        HRNL = MIN(NHRBLK, NCOMB-KB+1)',
            '        DO I = 1, NGRAPHS',
            '          DO %s = 1, HRNL' % lane,
            '            %s(I,%s) = AMP(KB+%s-1,I)' % (buf, lane, lane),
            '          ENDDO',
            '        ENDDO',
            '        DO %s = 1, HRNL' % lane,
            '          %s = KB + %s - 1' % (self.loop_var, lane)])
        # ... and the template's own ENDDO closes the row loop, so only the
        # block loop is left to close here.
        self.template_dict['hr_gather_close'] = '\n'.join([
            lane,
            '      ENDDO ! KB'])

    def generate_output_file(self):
        if not self.good_elements:
            misc.sprint("No helicity", self.input_file)
            self.write_zero_matrix_element()
            return

        atexit.register(self.clean_up)
        # The gather and the two chunkers below act on a fortran matrix
        # element only; a dialect without its blocks (C++) cuts its own.
        fortran = self.dialect.fortran_blocks
        # before read_orig: it rewrites the color flow lines as it reads them,
        # and how they spell an amplitude is what this decides
        if fortran:
            self.set_gather_lines()
        self.read_orig()
        # Two chunkers live here, one per backend, and exactly one of them
        # fires for any given matrix element. write_amp_chunks is madevent's:
        # it cuts template_dict['helas_calls'] up BEFORE the output is written,
        # and only for a matrix<i>_optim.f whose exporter left a matching
        # matrix<i>_ampchunk.f template next to it. split_helas_block is
        # standalone's: it re-reads the file just written and lifts the block
        # out of it, and only when the exporter set chunk_spec/chunk_stmts/
        # chunk_file. Neither backend configures the other's, so they never
        # both cut the same file -- do not "unify" them without checking that.
        if fortran:
            self.write_amp_chunks()
        self.read_template()
        if fortran:
            self.split_helas_block()
        atexit.unregister(self.clean_up)

    #===========================================================================
    # Splitting the recycled helas block out of MATRIX
    #===========================================================================
    # The recycled MATRIX holds the whole amplitude construction (externals,
    # shared wavefunctions, P1N currents, CombineAmp) as one straight-line
    # block. For a dense process that block is enormous -- g g > t t~ g g g
    # gives ~54k statements -- and a single function that size defeats the
    # optimizer: gfortran spends ~105 s at -O2 on it AND produces slower code
    # than if it were split (register allocation degrades on one huge body).
    #
    # Moving the block into its own file, cut into chunk subroutines that share
    # W/AMP by reference, and compiling that file at -O0 fixes both ends: the
    # block is CALL-bound (its work happens inside libdhelas, already compiled
    # at -O2), so its own optimization level barely matters for runtime.
    # Measured on g g > t t~ g g g: compile 105 s -> ~18 s, runtime 0.78 s ->
    # ~0.52 s, same matrix element.
    #
    # Small processes must stay monolithic: there the -O2 monolith optimizes
    # perfectly and splitting costs runtime (g g > t t~ g g: 0.19 -> 0.28 s).
    # Hence a threshold on the number of statements, not a chunk count.

    # a statement that opens a block we must not cut through
    _IF_THEN = re.compile(r'^\s*IF\s*\(.*\)\s*THEN\s*$', re.IGNORECASE)
    _END_IF = re.compile(r'^\s*END\s*IF\b', re.IGNORECASE)
    _AMP_INIT = re.compile(r'^\s*AMP\s*\(\s*:\s*,\s*:\s*\)\s*=', re.IGNORECASE)
    _BLOCK_START = re.compile(r'^\s*(CALL\s|IF\s*\(\s*IAND)', re.IGNORECASE)
    # What follows the helas calls: the color flows in the madevent templates
    # (which write them out, or open a helicity loop over them), or -- for a
    # driver that does something else entirely with AMP, as the standalone one
    # does -- an explicit marker comment right after the last call.
    _BLOCK_END = re.compile(r'^\s*(JAMP\s*\(|DO\s+K\s*=\s*1\s*,\s*NCOMB'
                            r'|C\s+END OF RECYCLED HELAS BLOCK)',
                            re.IGNORECASE)

    def _group_statements(self, block):
        """Group the block's physical lines into atomic units.

        A unit is a full fortran statement (continuation lines carry '&' or '$'
        in column 6, comments and blank lines attach to the statement they
        precede), and an IF(...)THEN ... ENDIF guard -- which is how a merged
        process' per-flavor mask wraps a P1N/CombineAmp pair -- is kept whole.
        """
        stmts, cur, depth = [], [], 0
        for line in block:
            stripped = line.strip()
            is_comment = bool(line) and line[0] in 'Cc*!'
            cont = len(line) > 5 and line[5] in '&$'
            if cur and (cont or is_comment or not stripped or depth > 0):
                cur.append(line)
            elif not cur:
                cur.append(line)
            else:
                stmts.append(cur)
                cur = [line]
            if not is_comment:
                if self._IF_THEN.match(line):
                    depth += 1
                elif self._END_IF.match(line) and depth > 0:
                    depth -= 1
                    # the ENDIF closes the guard: the unit is complete
                    if depth == 0:
                        stmts.append(cur)
                        cur = []
        if cur:
            stmts.append(cur)
        return stmts

    @staticmethod
    def _starts_with_combine(stmt):
        """A CombineAmp consumes the TMP its immediately preceding P1N call
        wrote, so a chunk must never begin with one."""
        for line in stmt:
            if line.strip() and not line[0] in 'Cc*!':
                return 'combineamp' in line.lower()
        return False

    def split_helas_block(self):
        """Move the recycled helas block of MATRIX into chunk subroutines in a
        separate file. No-op unless the caller configured chunk_stmts and a
        chunk_spec, or when the block is below the threshold.

        Returns the number of chunks written (0 when nothing was split)."""
        spec = getattr(self, 'chunk_spec', None)
        limit = getattr(self, 'chunk_stmts', 0)
        chunk_file = getattr(self, 'chunk_file', None)
        if not spec or not limit or not chunk_file:
            return 0

        with open(self.output_file) as fsock:
            lines = fsock.read().splitlines()

        def find(regex, start=0):
            for i in range(start, len(lines)):
                if regex.match(lines[i]):
                    return i
            return -1

        amp_init = find(self._AMP_INIT)
        if amp_init == -1:
            return 0
        begin = find(self._BLOCK_START, amp_init)
        if begin == -1:
            return 0
        end = find(self._BLOCK_END, begin)
        if end == -1:
            return 0

        stmts = self._group_statements(lines[begin:end])
        if len(stmts) <= limit:
            # small enough to stay in MATRIX: make sure no chunk file survives
            # from an earlier, larger pass.
            self.clean_chunk_files(chunk_file)
            return 0

        chunks, cur = [], []
        for stmt in stmts:
            if cur and len(cur) >= limit and not self._starts_with_combine(stmt):
                chunks.append(cur)
                cur = []
            cur.append(stmt)
        if cur:
            chunks.append(cur)
        if len(chunks) <= 1:
            self.clean_chunk_files(chunk_file)
            return 0

        prefix = spec['name']
        # Which shared objects the chunks take by reference: whichever of the
        # candidates the block actually mentions. Deriving it from the block
        # rather than from the caller keeps the signature right whatever the
        # enclosing MATRIX happens to declare -- IC only exists when the
        # crossing machinery threads it, the CURRENT_*_MASK arrays only for a
        # merged process.
        block_text = '\n'.join(lines[begin:end])
        used = [(name, decl) for name, decl in spec['candidates']
                if re.search(r'\b%s\b' % re.escape(name), block_text)]
        args = ', '.join(name for name, _ in used)
        preamble = '\n'.join(
            [spec['prologue']] + [decl for _, decl in used] +
            [spec['locals'], spec['epilogue']])
        preamble = Template(preamble).safe_substitute(self.template_dict)

        calls, bodies = [], []
        for i, chunk in enumerate(chunks, 1):
            name = '%s%d' % (prefix, i)
            calls.append('      CALL %s(%s)' % (name, args))
            body = ['      SUBROUTINE %s(%s)' % (name, args), preamble]
            for stmt in chunk:
                body.extend(stmt)
            body.append('      END')
            bodies.append('\n'.join(body))

        self.write_chunk_files(chunk_file, bodies)
        with open(self.output_file, 'w') as fsock:
            fsock.write('\n'.join(lines[:begin] + calls + lines[end:]) + '\n')
        return len(chunks)

    @staticmethod
    def clean_chunk_files(chunk_file):
        """Drop every chunk file of an earlier, larger pass. The makefile takes
        these with a wildcard, so an orphan left behind is still compiled and
        still linked."""

        stem = chunk_file[:-2] if chunk_file.endswith('.f') else chunk_file
        for stale in glob.glob('%s*.f' % stem):
            os.remove(stale)

    def write_chunk_files(self, chunk_file, bodies):
        """Spread the chunk subroutines over several source files.

        Cutting MATRIX into chunk subroutines makes the file compilable, but as
        long as they all land in ONE file the compiler still reads the whole
        thing as a single translation unit: one process, one core, and a heap
        that grows with the file. g g > 6g gives 419 MB and 9.8M lines, on
        which gfortran sat at 15 GB and climbing, single threaded, while the
        other 17 cores of the machine did nothing.

        The subroutines are independent -- they share W/AMP by reference and
        nothing else -- so which file each one lives in is free. Spread them
        over chunk_nfiles files and `make -j` compiles them at once, each
        process holding only its own share. Same trick, and the same reason, as
        the madevent side writing matrix<i>_optimamp<k>.f per chunk.

        Returns the list of files written."""

        stem = chunk_file[:-2] if chunk_file.endswith('.f') else chunk_file
        # a shorter sequence than last time must not leave live orphans behind:
        # the makefile picks these up with a wildcard.
        for stale in glob.glob('%s*.f' % stem):
            os.remove(stale)

        nfiles = getattr(self, 'chunk_nfiles', 0)
        if not nfiles or nfiles < 1:
            nfiles = 1
        nfiles = min(nfiles, len(bodies))

        written = []
        # contiguous, balanced: the first (len % nfiles) files take one extra,
        # which keeps the subroutine numbering monotonic across the set.
        per, extra = divmod(len(bodies), nfiles)
        at = 0
        for i in range(nfiles):
            take = per + (1 if i < extra else 0)
            path = '%s%d.f' % (stem, i + 1)
            with open(path, 'w') as fsock:
                fsock.write('\n\n\n'.join(bodies[at:at + take]) + '\n')
            written.append(path)
            at += take
        return written

    def clean_up(self):
        pass


# get_arguments walks its line character by character, and unfold_helicities
# asks it again for every object it unfolds out of that line: 905 351 calls over
# the 8 143 HELAS lines of g g > g g g g g, all but ~50 000 of them a repeat of
# the line just parsed, and 3.7 s of a 16.8 s (profiled) recycling step. Keep the
# last few answers -- the callers walk the file one line at a time, so a handful
# of slots is all it takes -- and hand out a copy, since a shared mutable list is
# not what a caller that goes on to substitute arguments into it expects.
_ARGUMENT_CACHE = {}
_ARGUMENT_CACHE_SIZE = 32


def get_arguments(line):
    '''Find the substrings separated by commas between the first
    closed set of parentheses in 'line'.
    '''
    try:
        return list(_ARGUMENT_CACHE[line])
    except KeyError:
        pass
    arguments = parse_arguments(line)
    if len(_ARGUMENT_CACHE) >= _ARGUMENT_CACHE_SIZE:
        _ARGUMENT_CACHE.clear()
    _ARGUMENT_CACHE[line] = arguments
    return list(arguments)


def parse_arguments(line):
    '''The uncached get_arguments.'''
    start_idx = None
    call_idx = line.upper().find('CALL ')
    if call_idx != -1:
        start_idx = line.find('(', call_idx)
    if start_idx is None or start_idx == -1:
        start_idx = line.find('(')
    if start_idx == -1:
        return ['']

    bracket_depth = 0
    element = 0
    arguments = ['']
    for i, char in enumerate(line):
        if i < start_idx:
            continue
        if char == '(':
            bracket_depth += 1
            if bracket_depth - 1 == 0:
                # This is the first '('. We don't want to add it to
                # 'arguments'
                continue
        if char == ')':
            bracket_depth -= 1
            if bracket_depth == 0:
                # We've reached the end
                break
        if char == ',' and bracket_depth == 1:
            element += 1
            arguments.append('')
            continue
        if bracket_depth > 0 and char != ' ':
            arguments[element] += char
    return arguments


def apply_args(old_line, all_the_args):
    call_idx = old_line.upper().find('CALL ')
    if call_idx == -1:
        function = (old_line.split('(')[0]).split()[-1]
        old_args = old_line.split(function)[-1]
        new_lines = [old_line.replace(old_args, f'({",".join(x)})\n')
                     for x in all_the_args]
        return ''.join(new_lines)

    call_arg_start = old_line.find('(', call_idx)
    if call_arg_start == -1:
        return old_line

    bracket_depth = 0
    call_arg_end = -1
    for i, char in enumerate(old_line[call_arg_start:], start=call_arg_start):
        if char == '(':
            bracket_depth += 1
        elif char == ')':
            bracket_depth -= 1
            if bracket_depth == 0:
                call_arg_end = i
                break
    if call_arg_end == -1:
        return old_line

    call_head = old_line[:call_arg_start]
    call_tail = old_line[call_arg_end+1:]
    new_lines = [f'{call_head}({",".join(args)}){call_tail}'
                 for args in all_the_args]
    
    return ''.join(new_lines)

def get_called_function(line):
    call_idx = line.upper().find('CALL ')
    if call_idx == -1:
        return None
    after_call = line[call_idx+5:]
    if '(' not in after_call:
        return None
    return after_call.split('(', 1)[0].strip().split()[-1]

def amplitude_split_lorentz(wanted_lorentz):
    """The P1N routines that the amplitude split calls, as (name, tags, outgoing)
    entries of the wanted Lorentz structures of an output: one per amplitude
    routine (outgoing 0) of `wanted_lorentz`."""

    return [(name, tuple(flag) + ('P1N',), -1)
            for (name, flag, out) in wanted_lorentz if out == 0]


def plan_amp_split(new_amps, is_wavefunction):
    """How to split a set of unfolded amplitudes into partial contractions.

    They all evaluate the same vertex at different helicities, so the column
    that carries the MOST distinct wavefunctions is the one worth peeling: the
    contraction of everything else is then shared by every amplitude that
    agrees on the remaining columns. Returns (peeled column, [group, ...]),
    each group a list of amplitudes in their original order, or None when there
    is no wavefunction column to peel.
    """
    if not new_amps:
        return None
    columns = [i for i, a in enumerate(new_amps[0].args) if is_wavefunction(a)]
    if not columns:
        return None
    occur = [collections.defaultdict(int) for _ in columns]
    for amp in new_amps:
        for j, i in enumerate(columns):
            occur[j][amp.args[i]] += 1
    peel = columns[[len(o) for o in occur].index(max(len(o) for o in occur))]
    rest = [o for j, o in enumerate(occur) if columns[j] != peel]

    # Which amplitudes carry a given wavefunction, one bit per amplitude. The
    # selection below was a rescan of every amplitude for every combination of
    # columns -- 12.5 million `w in amp.args` evaluations on g g > g g g g g,
    # the largest single cost left in the recycling step -- and it is an AND of
    # these masks instead. A HELAS call never uses the same wavefunction twice,
    # so a name identifies the column it came from and asking "is w anywhere in
    # this amplitude" is the same question as asking its column.
    amp_masks = {}
    for i, amp in enumerate(new_amps):
        bit = 1 << i
        for a in amp.args:
            amp_masks[a] = amp_masks.get(a, 0) | bit
    all_amps_mask = (1 << len(new_amps)) - 1

    groups = []
    for wfcts in product(*[o.keys() for o in rest]):
        # Select the amplitudes produced by wfcts
        mask = all_amps_mask
        for w in wfcts:
            mask &= amp_masks.get(w, 0)
            if not mask:
                break
        if not mask:
            continue
        # lowest bit first, so the group keeps the order of new_amps
        group = []
        while mask:
            low = mask & -mask
            group.append(new_amps[low.bit_length() - 1])
            mask ^= low
        groups.append(group)
    return peel, groups


def split_amps(line, new_amps, gauge):
    if not new_amps:
        return ''
    call_idx = line.upper().find('CALL ')
    call_arg_start = line.find('(', call_idx) if call_idx != -1 else -1
    called_function = get_called_function(line)
    if call_idx == -1 or call_arg_start == -1 or not called_function:
        return ''
    call_prefix = line[:call_idx]
    call_keyword = line[call_idx:call_idx+5]
    function_root = called_function.split('_0')[0]
    indent = re.match(r'\s*', call_prefix).group(0)
    guard_stmt = call_prefix.strip()
    guarded_call = guard_stmt.upper().startswith('IF')
    call_stmt_prefix = call_prefix if not guarded_call else (indent + '  ')
    fct = '%s%s%s' % (call_stmt_prefix, call_keyword, function_root)
    plan = plan_amp_split(new_amps, lambda a: "W(" in a)
    if plan is None:
        return ''
    to_remove, groups = plan

    lines = []
    for sub_amps in groups:
        if len(sub_amps) ==1:
            lines.append(apply_args(line, [i.args for i in sub_amps]).replace('\n',''))
            
            continue
                         
        # the next line is to make the code nicer 
        sub_amps.sort(key=lambda a: int(a.args[-1][:-1].split(',',1)[1]))
        windices = []
        hel_calculated = []
        iamp = 0
        local_lines = []
        for i,amp in enumerate(sub_amps):
            args = amp.args[:]   
            # Remove wav and get its index
            wcontract = args.pop(to_remove)
            windex = wcontract.split('(')[1].split(')')[0]
            windices.append(windex)
            amp_result,  args[-1]  =  args[-1], 'TMP(1)'
            
            if i ==0:
                # Call the original fct with P1N_...
                # Final arg is replaced with TMP(1)
                spin = function_root[to_remove]
                local_lines.append('%sP1N_%s(%s)' % (fct, to_remove+1, ', '.join(args)))

            hel, iamp = re.findall(r'AMP\((\d+),(\d+)\)', amp_result)[0]
            hel_calculated.append(hel)
            #lines.append(' %(result)s = TMP(3) * W(3,%(w)s) + TMP(4) * W(4,%(w)s)+'
            #             % {'result': amp_result, 'w':  windex}) 
            #lines.append('     &             TMP(5) * W(5,%(w)s)+TMP(6) * W(6,%(w)s)'
            #             % {'result': amp_result, 'w':  windex})
        if spin == "F" or ( spin == "V" and gauge !='FD'):
            suffix = ''
        elif spin == "S":
            suffix = 'S'
        elif spin == "V" and  gauge == "FD":
            suffix = "FD"
        else:
            raise Exception("split amp not supported for spin2, 3/2")

        local_lines.append("""%(call_prefix)s%(call_keyword)sCombineAmp%(suffix)s(%(nb)i,
     & (/%(hel_list)s/), 
     & (/%(w_list)s/),
     & TMP, W, AMP(1,%(iamp)s))""" % {'suffix':suffix,
                                      'call_prefix': call_stmt_prefix,
                                      'call_keyword': call_keyword,
                                      'nb': len(sub_amps),
                                      'hel_list': ','.join(hel_calculated),
                                      'w_list': ','.join(windices),
                                      'iamp': iamp
                                     })
        if guarded_call:
            if not guard_stmt.upper().endswith('THEN'):
                guard_stmt = '%s THEN' % guard_stmt
            lines.append('%s%s' % (indent, guard_stmt))
            lines.extend(local_lines)
            lines.append('%sENDIF' % indent)
        else:
            lines.extend(local_lines)

            
    #lines.append('')
    return '\n'.join(lines)

def get_num(wav):
    name = wav.name
    between_brackets = re.search(r'\(.*?\)', name).group()
    num = int(between_brackets[1:-1].split(',')[-1])    
    return num

def undo_multiline(old_line, new_line):
    new_line = new_line[6:]
    old_line = old_line.replace('\n','')
    return f'{old_line}{new_line}'

def do_multiline(line):
    if "!" in line:
        line,comment  = line.split("!",1)
    else: 
        comment = None
    char_limit = 72
    if len(line) > char_limit:
        indent = ''
        for char in line[6:]:
            if char == ' ':
                indent += char
            else:
                break

        # The split must leave at least one character of the statement on the
        # first line. Searching from column 0 lets a statement with no internal
        # blank before the limit -- JAMPF(2,1)=+2D0*(-IMAG1*JAMP(3,1)-...) is
        # one, and so is any long JAMP -- split inside its own indent: the
        # first line comes out blank and the continuation after it then
        # attaches to the PREVIOUS statement, which fortran rejects.
        first_split = 6 + len(indent)

        split_line = []
        remaining = line
        floor = first_split
        while len(remaining) > char_limit:
            split_at = remaining.rfind(' ', floor + 1, char_limit + 1)
            if split_at <= floor:
                split_line.append(remaining[:char_limit])
                remaining = remaining[char_limit:]
            else:
                split_line.append(remaining[:split_at+1])
                remaining = remaining[split_at+1:]
            # the continuations carry no indent of their own, it is prepended
            # by the join below
            floor = 0
        split_line.append(remaining)

        line = f'\n     ${indent}'.join(split_line)
    if not comment:
        return line
    else:
        return f"{line} ! {comment}"
def int_to_string(i):
    if i == 1:
        return '+1'
    if i == 0:
        return ' 0'
    if i == -1:
        return '-1'
    else:
        print(f'How can {i} be a helicity?')
        set_trace()
        exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', help='The file containing the '
                                          'original matrix calculation')
    parser.add_argument('hel_file', help='The file containing the '
                                         'contributing helicities')
    parser.add_argument('--hf-off', dest='hel_filt', action='store_false', default=True, help='Disable helicity filtering')
    parser.add_argument('--as-off', dest='amp_splt', action='store_false', default=True, help='Disable amplitude splitting')

    args = parser.parse_args()

    with open(args.hel_file, 'r') as file:
        good_elements = file.readline().split()

    recycler = HelicityRecycler(good_elements)

    recycler.hel_filt = args.hel_filt
    recycler.amp_splt = args.amp_splt

    recycler.set_input(args.input_file)
    recycler.set_output('green_matrix.f')
    recycler.set_template('template_matrix1.f')

    recycler.generate_output_file()

if __name__ == '__main__':
    main()
