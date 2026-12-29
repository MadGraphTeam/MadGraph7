"""Read the ME journal of an mg7 NLO output and replay it in a Fortran output.

An ``output --me_exporter=mg7`` NLO output evaluates its real-emission matrix
elements with MadMatrix. With ``MG7_ME_JOURNAL=1`` it records every such
evaluation (Template/NLO/SubProcesses/me_journal.f90 writes the journal and
defines its format). This module evaluates the same requests with the
generated Fortran matrix elements of an ``output --me_exporter=fortran`` of
the same process (the reference) and compares them point by point
(dev/notes/nlo_mg7_fortran_free_phase3e.md, "Item 3", gate G2).

Command line::

    python -m madgraph.various.me_journal replay REFERENCE JOURNAL [JOURNAL ...]
        [--quad] [--tolerance 1e-12] [--absolute-floor 1e-30] [--json OUT]
        [--work DIR] [--max-requests N] [--quad-sample N] [--worst N]

1. **Journal.** ``read_journal`` reads the header, the META keys, the
   manifest of the P directory (``nlo_real_manifest.json``), the param card
   the PARAM records (the constants that the bridge sets in the libraries)
   and the REQ/RES pairs, every real decoded exactly from its binary64 bits.
   Unknown keys and record types are skipped, and so is an incomplete last
   line. A request with ``ge``, g_s at the extra scale of the parameters
   that running.py evolves, needs the running constants among the PARAM
   records (``Journal.running``).

2. **Mapping.** A request names its physical process by the identity of its
   FKS row in the manifest (``fks_common.external_process_identity``).
   ``map_identity`` finds the reference P directory and FKS sector whose
   ``born_support.json`` lists the same process: exactly first, else up to a
   permutation of the legs with identical states (incoming legs stay
   incoming, so both incoming orders are found); the momenta follow the
   permutation. The constraint part of the identity must be equal.

3. **Replay.** Per reference P directory, ``ReplayBuild`` copies the model,
   the HELAS library and the needed real matrix elements into a work
   directory (the reference is never written), generates a main program
   from madgraph/iolibs/template_files/me_journal_replay.f that calls
   ``SMATRIX<n>_AMP`` through a SELECT on the sector, and compiles it with
   the compiler and flags of the reference's makefiles, as GNU make
   evaluates them (Source/make_opts, the MODEL and DHELAS makefiles, and
   the recipe of the real matrix elements in makefile_fks_dir:
   ``-fno-automatic``, or ``-frecursive`` in an OpenMP build). ``--quad``
   builds the same sources again with ``-freal-8-real-16``. A build in
   ``--work`` is reused only when the reference files it was made from (by
   content), the card and the flags are unchanged. The param card of the
   journal is compiled in, as
   the reference's ``param_card.inc`` (with every digit, as treatcards
   writes it). All requests
   of a P directory go through one run of the program, in journal order, so
   that the helicity filter of the Fortran reals learns on the same points
   as in a run of the reference; the quadruple-precision run sums all
   helicities at every point. For a model whose parameters running.py
   evolves, the program also links the reference's Source/RUNNING and
   stands in for ALPHAS, through which the model evolves them: it gives
   g_s at the extra scale from ``ge`` of the request and at the scale of
   each block of running parameters from the journal, and the flavour
   number of beta0 from the journal, so that the reference evolves the
   parameters as the run did. A request with ``ge`` = 0, for which the
   model set no extra scale (``test_soft_col_limits``), keeps the
   param-card values, as the run did. Requests with other running
   constants go through another run of the program.

4. **Comparison.** Per request and per coupling-power tuple within the
   NLO_ORDERS of the reference (the components that the run keeps: the
   libraries also compute those above when the process has them), a
   component passes when ``|mg7 - ref| <= floor + tol * max_k |ref_k|`` (``tol`` =
   1e-12 and ``floor`` = 1e-30 by default; the maximum is over the
   components of the request; a component on one side only is zero on the
   other). The relative difference of a request is the difference beyond
   the floor, ``max_k max(0, |mg7_k - ref_k| - floor) / max_k |ref_k|``, so
   a request passes exactly when it is at most ``tol``, and the counters
   above 1e-12 count the failures. A result that is not a number fails,
   unless both sides are not a number (counted apart). Per FKS row of the
   journal (all journals of one mg7 P directory together) and per reference
   P directory, the tool counts the requests above 1e-12, 1e-9, 1e-7, 1e-5
   and 1e-3, and the "floored" ones, whose largest reference value is below
   ``floor / tol``: the floor, not the tolerance, decides those (matrix
   elements of high multiplicity, in GeV^(4-2n), can be that small; lower
   ``--absolute-floor`` for them). The worst requests are kept with their
   momenta.

5. **Quadruple precision.** With ``--quad`` every failing request, and a
   sample of passing ones, is evaluated again in quadruple precision, at
   the same binary64 momenta and couplings. With ``d_mg7`` and
   ``d_fortran`` the relative distances of both double results from it,
   and ``kappa`` the input inconsistency of the point (``input_inconsistency``:
   how far the binary64 momenta are from conserving momentum and from the
   mass shells of the card's BLOCK MASS, relative to the smallest
   invariant), a failing request gets the verdict

   * ``fortran-off``: ``d_mg7 <= tol``: mg7 agrees with the quadruple
     value, the Fortran double does not;
   * ``conditioning``: ``d_mg7 <= max(10 d_fortran, 100 kappa)``
     (``QUAD_FACTOR``, ``INCONSISTENCY_FACTOR``; the first term is dropped
     when the Fortran double is not a number): the point is
     ill-conditioned for both evaluators, which G2 allows. Near a soft or
     collinear limit the rounding of the momenta alone moves the matrix
     element by about ``kappa`` (the DY journals give ``d/kappa`` up to 55
     for mg7 and 79 for Fortran), so there the quadruple value is no better
     defined than that and both doubles may differ from it;
   * ``mg7-off``: mg7 is further than that: not explained. At an ordinary
     point (kappa ~ 1e-16, Fortran within ~1e-15 of quad) this catches any
     mg7 error above ~1e-12;
   * ``quad-nan``: the quadruple-precision value is not a number.

**Exit status.** 0 when every request maps and every failing request is
explained (``fortran-off`` or ``conditioning``); 1 when a request maps
nowhere, a failure has no quadruple-precision verdict (no ``--quad``) or its
verdict is ``mg7-off`` or ``quad-nan``; 2 for an unreadable journal, a
refused request or a reference that cannot be built or run. ``fortran-off``
does not fail the replay, which validates mg7, but it is counted: at an
ordinary point it would point to the reference or to the replay itself.

The reference compiles the card of the journal as an NLO run of it does:
with the widths that ``treatcards`` sets to zero (``nlo_card_overrides``:
those of the coloured particles of the Born processes, for the gauge
cancellations of the real emission). MadMatrix drops the same widths of its
own (``zerowidth_external``), from the card as written, which the mg7 output
hands it.

Limitations: only ``kind=real`` requests are replayed (other kinds are
counted and skipped). A request whose process is a non-representative member of a
grouped reference sector is evaluated with the representative's flavour,
as the reference does. The model state that keys the helicity filter of the
reference is reduced to G, ge (and e), the quantities a replay changes.
"""

from __future__ import absolute_import, division, print_function

import argparse
import array
import collections
import concurrent.futures
import decimal
import fractions
import gzip
import hashlib
import heapq
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile


#: The relative differences that are counted.
THRESHOLDS = (1e-12, 1e-9, 1e-7, 1e-5, 1e-3)
#: Absolute part of the comparison bound.
ABSOLUTE_FLOOR = 1e-30
DEFAULT_TOLERANCE = 1e-12
#: A failing request is explained by the conditioning of its point when mg7
#: is no further from the quadruple-precision value than QUAD_FACTOR times
#: the Fortran double, or than INCONSISTENCY_FACTOR times the input
#: inconsistency of the point (input_inconsistency).
QUAD_FACTOR = 10.
INCONSISTENCY_FACTOR = 100.
#: Passing requests evaluated in quadruple precision per P directory.
DEFAULT_QUAD_SAMPLE = 50
DEFAULT_WORST = 5

VERDICT_FORTRAN_OFF = 'fortran-off'
VERDICT_CONDITIONING = 'conditioning'
VERDICT_MG7_OFF = 'mg7-off'
VERDICT_QUAD_NAN = 'quad-nan'
EXPLAINED = (VERDICT_FORTRAN_OFF, VERDICT_CONDITIONING)

#: Added to every compilation of the quadruple-precision build (the other
#: flags are the reference's, see ReplayBuild).
QUAD_FFLAGS = ('-freal-8-real-16',)
#: Environment variables that would override the flags of the reference's
#: makefiles (make_flags drops them, as a plain build of the output has them
#: unset).
MAKE_ENVIRONMENT = ('FC', 'F77', 'FFLAGS', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS', 'MAKEFLAGS',
                    'MFLAGS', 'GNUMAKEFLAGS', 'MAKELEVEL', 'MAKEFILES')
#: The UMAMI names of the running constants (PARAM records): the flavour
#: number of beta0, and g_s at the scale of a block (the block name follows).
RUNNING_FLAVOURS = 'umami:running_flavours'
RUNNING_G0 = 'umami:running_g0:'
#: Build products that are not inputs of a build (digest of the reference).
BUILD_PRODUCTS = ('.o', '.mod', '.a', '.so', '.dylib', '.pyc')

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, 'iolibs', 'template_files',
                        'me_journal_replay.f')

#: Decimal arithmetic for the quadruple-precision comparison.
_DECIMAL = decimal.Context(prec=50)


class JournalError(Exception):
    """A journal that cannot be read or replayed."""


class ReplayError(Exception):
    """A reference that cannot be mapped, built or run."""


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------

def decode_real(text):
    """The binary64 number of 16 hexadecimal digits (big-endian bits)."""
    if len(text) != 16:
        raise ValueError('not 16 hexadecimal digits: %r' % text)
    return struct.unpack('>d', bytes.fromhex(text))[0]


def encode_real(value):
    """The 16 upper-case hexadecimal digits of the bits of a binary64."""
    return struct.pack('>d', value).hex().upper()


def decode_reals(text):
    """A comma-separated list of encoded reals, as an array('d'). Every item
    must have exactly 16 digits."""
    items = text.split(',')
    if not text or any(len(item) != 16 for item in items):
        raise ValueError('not a list of 16-digit reals: %r' % text[:80])
    return array.array('d', struct.unpack('>%dd' % len(items),
                                          bytes.fromhex(''.join(items))))


# --------------------------------------------------------------------------
# Journal
# --------------------------------------------------------------------------

class Request(object):
    """One REQ record and its RES."""

    __slots__ = ('id', 'kind', 'row', 'real', 'flav', 'g', 'e', 'mur',
                 'momenta', 'ge', 'local', 'weights', 'journal')

    def __init__(self, id, kind, row, real, flav, g, e, mur, momenta, ge=None):
        self.id = id
        self.kind = kind
        self.row = row
        self.real = real
        self.flav = flav
        self.g = g
        self.e = e
        self.mur = mur
        self.momenta = momenta
        #: g_s at the extra scale of the running parameters, or None
        self.ge = ge
        self.local = None
        self.weights = None
        self.journal = None

    def legs(self):
        """The momenta as (E, px, py, pz) per leg."""
        return [tuple(self.momenta[4 * i:4 * i + 4])
                for i in range(len(self.momenta) // 4)]


class Journal(object):
    """The content of one journal file."""

    def __init__(self, path):
        self.path = path
        self.version = None
        self.meta = collections.OrderedDict()
        self.manifest_lines = []
        self.card_lines = []
        #: the PARAM records: UMAMI name -> value
        self.parameters = collections.OrderedDict()
        self.requests = []
        #: why records were skipped: reason -> count
        self.skipped = collections.Counter()
        self._manifest = None
        self._rows = None
        self._local_orders = {}

    @property
    def manifest(self):
        if self._manifest is None:
            if not self.manifest_lines:
                raise JournalError('%s: no MANIFEST record (META MANIFEST-FILE=%s)'
                                   % (self.path, self.meta.get('MANIFEST-FILE')))
            try:
                self._manifest = json.loads('\n'.join(self.manifest_lines))
            except ValueError as error:
                raise JournalError('%s: the MANIFEST records are not JSON (%s); '
                                   'a line longer than 4096 characters is cut by '
                                   'the writer' % (self.path, error))
        return self._manifest

    @property
    def card(self):
        if not self.card_lines:
            raise JournalError('%s: no CARD record (META CARD-FILE=%s)'
                               % (self.path, self.meta.get('CARD-FILE')))
        return '\n'.join(self.card_lines) + '\n'

    @property
    def running(self):
        """The running constants that the bridge set, as (nf, blocks):
        the flavour number of beta0, and blocks maps the lower-case name of
        each param-card block of running parameters to g_s at its scale, in
        name order. None when the journal records none."""
        blocks = collections.OrderedDict(
            (name[len(RUNNING_G0):], value)
            for name, value in sorted(self.parameters.items())
            if name.startswith(RUNNING_G0))
        if not blocks:
            return None
        for block in blocks:
            if not re.match(r'^[a-z0-9_]+$', block):
                raise JournalError('%s: %s%s is not the name of a param-card block'
                                   % (self.path, RUNNING_G0, block))
        nf = self.parameters.get(RUNNING_FLAVOURS)
        if nf is None or nf != int(nf) or not 0 <= nf <= 6:
            raise JournalError('%s: running constants without a flavour number '
                               '(PARAM %s %r)' % (self.path, RUNNING_FLAVOURS, nf))
        return int(nf), blocks

    def row(self, number):
        """The fks_rows entry of the manifest with this fks_row."""
        if self._rows is None:
            self._rows = dict((entry['fks_row'], entry)
                              for entry in self.manifest['fks_rows'])
        try:
            return self._rows[number]
        except KeyError:
            raise JournalError('%s: row %d is not in the manifest' % (self.path, number))

    def request_identity(self, request):
        """The identity of the physical process of a request, as nested
        tuples: the row's identity, with the PDGs of the requested flavour
        of the real if it is not the row's own."""
        row = self.row(request.row)
        identity = freeze(row['identity'])
        if request.flav != row.get('madmatrix_flavour_index', request.flav):
            reals = dict((entry['id'], entry)
                         for entry in self.manifest['real_matrix_elements'])
            pdgs = reals[request.real]['local_flavours'][request.flav]
            identity = (identity[0], tuple((pdg,) + tuple(leg[1:])
                                           for pdg, leg in zip(pdgs, identity[1])))
        return identity

    def order_names(self):
        return list(self.manifest['split_order_names'])

    def local_orders(self, request):
        """For each local value of a request, its coupling powers as a dict:
        local value k has the powers of the global AMP_SPLIT position
        local_to_global[k] of its row."""
        if request.row not in self._local_orders:
            names = self.order_names()
            orders = self.manifest['global_squared_orders']
            self._local_orders[request.row] = [
                dict(zip(names, orders[position - 1]))
                for position in self.row(request.row)['local_to_global']]
        return self._local_orders[request.row]


def _open_text(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt')
    return open(path)


def read_journal(source, max_requests=None, path=None):
    """Read a journal from a path or an iterable of lines (with their end
    of line). Return a Journal. Stop after max_requests requests."""
    if isinstance(source, str):
        with _open_text(source) as stream:
            return read_journal(stream, max_requests, path=source)
    journal = Journal(path or '<journal>')
    pending = {}
    previous = None
    for line in source:
        if previous is not None:
            _read_record(journal, previous, pending)
            if max_requests is not None and len(journal.requests) >= max_requests:
                previous = None
                break
        previous = line
    if previous is not None:
        if previous.endswith('\n'):
            _read_record(journal, previous, pending)
        else:
            journal.skipped['incomplete last line'] += 1
    if journal.version is None:
        raise JournalError('%s: not an ME journal (no "MG7 ME journal" line)'
                           % journal.path)
    if pending:
        journal.skipped['request without result'] += len(pending)
    if journal.running is None and any(request.ge is not None
                                       for request in journal.requests):
        raise JournalError('%s: requests with ge= (g_s at the extra scale of running '
                           'parameters) but no running constants (PARAM %s<block>)'
                           % (journal.path, RUNNING_G0))
    return journal


def _read_record(journal, line, pending):
    line = line.rstrip('\n').rstrip('\r')
    if journal.version is None:
        match = re.match(r'MG7 ME journal (\d+)\s*$', line)
        if not match:
            raise JournalError('%s: not an ME journal: %r' % (journal.path, line[:80]))
        journal.version = int(match.group(1))
        if journal.version != 1:
            raise JournalError('%s: journal version %d, this reader knows 1'
                               % (journal.path, journal.version))
        return
    tag, _, rest = line.partition(' ')
    if tag == 'MANIFEST':
        journal.manifest_lines.append(rest)
    elif tag == 'CARD':
        journal.card_lines.append(rest)
    elif tag == 'META':
        for token in rest.split():
            key, sep, value = token.partition('=')
            if sep:
                journal.meta[key] = value
    elif tag == 'PARAM':
        tokens = rest.split()
        try:
            name, value = tokens[0], decode_real(tokens[1])
        except (IndexError, ValueError):
            raise JournalError('%s: malformed parameter %r' % (journal.path, line[:80]))
        if journal.parameters.setdefault(name, value) != value:
            raise JournalError('%s: parameter %s has two values' % (journal.path, name))
    elif tag == 'REQ':
        request = _read_request(journal, rest)
        if request is not None:
            pending[request.id] = request
    elif tag == 'RES':
        tokens = rest.split()
        if not tokens:
            journal.skipped['malformed RES'] += 1
            return
        try:
            request = pending.pop(int(tokens[0]), None)
        except ValueError:
            raise JournalError('%s: malformed result %r' % (journal.path, line[:80]))
        if request is None:
            journal.skipped['result without request'] += 1
            return
        keys = _keys(tokens[1:])
        if 'local' not in keys:
            journal.skipped['result without local'] += 1
            return
        try:
            request.local = decode_reals(keys['local'])
            if 'w' in keys:
                request.weights = decode_reals(keys['w'])
        except ValueError as error:
            raise JournalError('%s: malformed result %s (%s)' % (journal.path, tokens[0], error))
        request.journal = journal
        journal.requests.append(request)
    else:
        journal.skipped['record %s' % (tag or '<empty>')] += 1


def _keys(tokens):
    keys = {}
    for token in tokens:
        key, sep, value = token.partition('=')
        if sep:
            keys[key] = value
    return keys


def _read_request(journal, rest):
    tokens = rest.split()
    keys = _keys(tokens[1:])
    kind = keys.get('kind')
    if kind != 'real':
        journal.skipped['kind %s' % kind] += 1
        return None
    try:
        return Request(int(tokens[0]), kind, int(keys['row']), int(keys['real']),
                       int(keys['flav']), decode_real(keys['g']), decode_real(keys['e']),
                       decode_real(keys['mur']) if 'mur' in keys else None,
                       decode_reals(keys['p']),
                       decode_real(keys['ge']) if 'ge' in keys else None)
    except (KeyError, ValueError) as error:
        raise JournalError('%s: malformed request %s (%s)' % (journal.path, tokens[0], error))


# --------------------------------------------------------------------------
# Identities and mapping
# --------------------------------------------------------------------------

def freeze(value):
    """JSON lists as nested tuples, for comparisons and dictionary keys."""
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def match_identity(identity, candidate):
    """How the legs of identity (a request) fill those of candidate (a
    reference process): perm with perm[k] = the request leg at reference leg
    k, or None if they are not the same process. The constraints must be
    equal and every leg state (PDG, incoming or final, polarisation, tag,
    onshell) equal to the state of the leg it takes, so incoming legs stay
    incoming. Identical legs keep their relative order."""
    identity, candidate = freeze(identity), freeze(candidate)
    if identity[0] != candidate[0] or len(identity[1]) != len(candidate[1]):
        return None
    if identity[1] == candidate[1]:
        return list(range(len(identity[1])))
    unused = collections.defaultdict(collections.deque)
    for index, leg in enumerate(identity[1]):
        unused[leg].append(index)
    perm = []
    for leg in candidate[1]:
        if not unused[leg]:
            return None
        perm.append(unused[leg].popleft())
    return perm


class ReferenceSector(object):
    """One FKS sector of a reference P directory."""

    def __init__(self, pdir, sector, real, processes):
        self.pdir = pdir
        self.sector = sector
        self.real = real
        self.processes = [freeze(process) for process in processes]


class Reference(object):
    """The P directories and FKS sectors of a --me_exporter=fortran output."""

    def __init__(self, path, sectors=None, order_names=None, nlo_orders=None):
        self.path = path
        #: ReferenceSector, in P directory and sector order
        self.sectors = sectors or []
        #: P directory -> its split-order names (orders.inc)
        self.order_names = order_names or {}
        #: P directory -> the largest coupling powers the run keeps (NLO_ORDERS
        #: of orders.inc), in the order of its split-order names
        self.nlo_orders = nlo_orders or {}

    def pdir_sectors(self, pdir):
        """sector -> real ME number of a P directory."""
        return collections.OrderedDict((entry.sector, entry.real)
                                       for entry in self.sectors if entry.pdir == pdir)


def load_reference(path):
    """Read the born_support.json and orders.inc of every P directory."""
    subprocesses = os.path.join(path, 'SubProcesses')
    if not os.path.isdir(subprocesses):
        raise ReplayError('%s is not an output directory (no SubProcesses)' % path)
    reference = Reference(os.path.abspath(path))
    for pdir in sorted(os.listdir(subprocesses)):
        support = os.path.join(subprocesses, pdir, 'born_support.json')
        if not (pdir.startswith('P') and os.path.isfile(support)):
            continue
        with open(support) as stream:
            data = json.load(stream)
        for entry in data['sectors']:
            reference.sectors.append(ReferenceSector(pdir, entry['sector'], entry['real'],
                                                     entry['processes']))
        orders = os.path.join(subprocesses, pdir, 'orders.inc')
        reference.order_names[pdir] = read_order_names(orders)
        reference.nlo_orders[pdir] = read_nlo_orders(orders)
    if not reference.sectors:
        raise ReplayError('%s has no P directory with a born_support.json: a '
                          '--me_exporter=fortran NLO output is needed' % path)
    return reference


def read_order_names(path):
    """The split-order names of orders.inc (DATA ORDERNAMES / ... /), in the
    order of the coupling powers of AMP_SPLIT_POS_TO_ORDERS."""
    with open(path) as stream:
        text = stream.read()
    match = re.search(r"DATA\s+ORDERNAMES\s*/(.*?)/", text, re.I | re.S)
    if not match:
        raise ReplayError('%s: no DATA ORDERNAMES' % path)
    return re.findall(r"'\s*([^']*?)\s*'", match.group(1))


def read_nlo_orders(path):
    """The NLO_ORDERS of orders.inc (DATA NLO_ORDERS / ... /), in the order
    of read_order_names: the largest coupling powers that the FKS driver
    keeps, for either exporter (nlo_real_offload.f90 skips the components
    of the MadMatrix reals above them)."""
    with open(path) as stream:
        text = stream.read()
    match = re.search(r"DATA\s+NLO_ORDERS\s*/(.*?)/", text, re.I | re.S)
    if not match:
        raise ReplayError('%s: no DATA NLO_ORDERS' % path)
    return tuple(int(value) for value in match.group(1).replace(',', ' ').split())


class Mapping(object):
    """Where a request goes in the reference."""

    __slots__ = ('pdir', 'sector', 'real', 'perm', 'exact', 'representative')

    def __init__(self, pdir, sector, real, perm, exact, representative):
        self.pdir = pdir
        self.sector = sector
        self.real = real
        self.perm = perm
        self.exact = exact
        self.representative = representative

    def as_dict(self):
        return dict((key, getattr(self, key)) for key in self.__slots__)


def map_identity(identity, reference):
    """The Mapping of a process identity, or None. An exact match in any
    P directory wins over a permuted one; then the first sector in order."""
    identity = freeze(identity)
    for exact in (True, False):
        for entry in reference.sectors:
            for index, process in enumerate(entry.processes):
                if exact:
                    if process != identity:
                        continue
                    perm = list(range(len(identity[1])))
                else:
                    perm = match_identity(identity, process)
                    if perm is None:
                        continue
                return Mapping(entry.pdir, entry.sector, entry.real, perm, exact, index == 0)
    return None


def permute_momenta(momenta, perm):
    """Momenta of the reference legs: leg k takes request leg perm[k]."""
    out = array.array('d')
    for leg in perm:
        out.extend(momenta[4 * leg:4 * leg + 4])
    return out


def map_requests(journals, reference):
    """Map the requests of the journals. Return (groups, unmapped, rows):
    groups maps (reference P directory, card key, running constants) to a
    list of (request, mapping), the running constants as running_key
    gives them; unmapped lists the requests that map nowhere; rows maps
    (journal path, row, flav) to its Mapping (or None)."""
    groups = collections.OrderedDict()
    unmapped = []
    rows = collections.OrderedDict()
    for journal in journals:
        card = card_key(journal.card)
        running = running_key(journal.running)
        for request in journal.requests:
            key = (journal.path, request.row, request.flav)
            if key not in rows:
                rows[key] = map_identity(journal.request_identity(request), reference)
            mapping = rows[key]
            if mapping is not None and len(request.momenta) != 4 * len(mapping.perm):
                raise JournalError('%s: request %d has %d momentum components for %d legs'
                                   % (journal.path, request.id, len(request.momenta),
                                      len(mapping.perm)))
            if mapping is None:
                unmapped.append(request)
                continue
            groups.setdefault((mapping.pdir, card, running), []).append((request, mapping))
    return groups, unmapped, rows


def running_key(running):
    """The running constants (nf, blocks) of Journal.running as a key:
    None, or (nf, ((block, g0), ...))."""
    if running is None:
        return None
    nf, blocks = running
    return (nf, tuple(blocks.items()))


def card_key(card_text):
    return hashlib.sha256(card_text.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# Replay program
# --------------------------------------------------------------------------

def sector_dispatch(sectors):
    """The CASE blocks of the replay program: sectors is a mapping sector ->
    real ME number; the sectors of one real share a CASE."""
    by_real = collections.OrderedDict()
    for sector, real in sorted(sectors.items()):
        by_real.setdefault(real, []).append(sector)
    lines = []
    for real in sorted(by_real):
        numbers = [str(sector) for sector in by_real[real]]
        chunks = [numbers[i:i + 12] for i in range(0, len(numbers), 12)]
        text = '        CASE (' + ', '.join(chunks[0])
        for chunk in chunks[1:]:
            lines.append(text + ',')
            text = '     $    ' + ', '.join(chunk)
        lines.append(text + ')')
        lines.append('          CALL SMATRIX%d_AMP(P,RET,ANS)' % real)
    return '\n'.join(lines)


def generate_replay_source(sectors, blocks=(), template=None, running=()):
    """The Fortran source of the replay program for a P directory whose
    used sectors are given as sector -> real ME number, and whose running
    parameters (their Fortran names, running_parameter_names) are set by
    the param-card blocks named in blocks."""
    if template is None:
        with open(TEMPLATE) as stream:
            template = stream.read()
    scales = '\n'.join('      BLOCK_SCALE(%d) = MDL__%s__SCALE' % (i, block.upper())
                       for i, block in enumerate(blocks, 1))
    card = []
    if running:
        card = ['      DOUBLE PRECISION CARD_VALUE(%d)' % len(running),
                '      SAVE CARD_VALUE',
                '      IF (SAVE_VALUES) THEN']
        card += ['        CARD_VALUE(%d) = %s' % (i, name) for i, name in enumerate(running, 1)]
        card += ['      ELSE']
        card += ['        %s = CARD_VALUE(%d)' % (name, i) for i, name in enumerate(running, 1)]
        card += ['      ENDIF']
    return template.replace('{{DISPATCH}}', sector_dispatch(sectors)) \
        .replace('{{BLOCK_SCALES}}', scales).replace('{{RUNNING_CARD}}', '\n'.join(card))


def running_parameter_names(model_dir):
    """The Fortran names of the parameters that the model library in
    model_dir evolves: those its C_RUNNING_<k> (couplings.f) set from COUT,
    in their order."""
    with open(os.path.join(model_dir, 'couplings.f')) as stream:
        text = stream.read()
    names = []
    for name in re.findall(r'^\s+(MDL_\w+)\s*=\s*COUT\(\d+\)\s*$', text, re.M | re.I):
        if name.upper() not in names:
            names.append(name.upper())
    return names


def write_param_card_inc(card_text, ident_card, input_inc, default_card, need_mp,
                         overrides=None):
    """The param_card.inc of the reference for this card, as treatcards
    writes it, with every digit of the card.
    overrides, {(block, lhaid): value}, are the entries the NLO run
    compiles differently from the card (nlo_card_overrides)."""
    from madgraph.models import check_param_card
    card = check_param_card.ParamCard(card_text)
    default = check_param_card.ParamCard(default_card) if default_card else None
    overrides = overrides or {}
    lines = []
    written = set()

    def value_of(block, lhaid):
        if (block, tuple(lhaid)) in overrides:
            return overrides[(block, tuple(lhaid))]
        for source in (card, default):
            if source is None or block not in source:
                continue
            try:
                return float(source[block].get(tuple(lhaid)).value)
            except KeyError:
                continue
        if block == 'loop':
            return 91.188
        raise ReplayError('the card has no %s %s and the reference no default for it'
                          % (block, ' '.join(str(i) for i in lhaid)))

    with open(ident_card) as stream:
        for line in stream:
            if line.startswith('c  ') or line.startswith('ccccc'):
                continue
            split = line.split()
            if len(split) < 3:
                continue
            block = split[0].lower()
            if block in ('ldme', 'onium_mass'):
                continue
            lhaid = [int(i) for i in split[1:-1]]
            variable = split[-1]
            if lhaid == [0]:
                value = block_scale(card, default, block)
            else:
                value = value_of(block, lhaid)
                if block == 'decay' and value_of('mass', lhaid) < 0:
                    value = -value
            lines.append('      %s = %s' % (variable, fortran_double(value)))
            written.add(variable.lower())
            if need_mp:
                lines.append('      mp__%s = %r_16' % (variable, value))
    if os.path.exists(input_inc):
        with open(input_inc) as stream:
            scales = sorted(set(re.findall(r'mdl__(\w*)__scale', stream.read(), re.I)))
        for block in scales:
            if ('mdl__%s__scale' % block).lower() not in written:
                lines.append('      mdl__%s__scale = %s'
                             % (block, fortran_double(block_scale(card, default, block))))
    return '\n'.join(lines) + '\n'


_CARD_OVERRIDES = {}


def nlo_card_overrides(reference_path, card_text):
    """The entries of the param card card_text that an NLO run of the
    reference compiles differently from the card, as {(block, lhaid):
    value}: the widths that treatcards sets to zero, and ntadpole with the
    EW Sudakov approximation (zero_nlo_widths of the run interface, applied
    to the Born particles of the reference as in its run)."""
    key = (reference_path, card_key(card_text))
    if key in _CARD_OVERRIDES:
        return _CARD_OVERRIDES[key]
    from madgraph.interface import common_run_interface as run_interface
    from madgraph.models import check_param_card
    from madgraph.various import banner
    if not os.path.isdir(os.path.join(reference_path, 'bin', 'internal', 'ufomodel')):
        raise ReplayError('%s has no bin/internal/ufomodel: the widths that its NLO run '
                          'sets to zero are not known' % reference_path)
    card = check_param_card.ParamCard(card_text)

    def values():
        return dict(((name, tuple(param.lhacode)), param.value)
                    for name, block in card.items() for param in block)

    before = values()
    characteristics = banner.ProcCharacteristic(
        os.path.join(reference_path, 'SubProcesses', 'proc_characteristics'))
    path = list(sys.path)
    try:
        model = run_interface.import_internal_ufo(reference_path)
        run_interface.zero_nlo_widths(card, model,
                                      run_interface.final_initial_state_pids(reference_path),
                                      characteristics)
    finally:
        sys.path[:] = path
    overrides = dict((entry, float(value)) for entry, value in values().items()
                     if before.get(entry) != value)
    _CARD_OVERRIDES[key] = overrides
    return overrides


def block_scale(card, default, block):
    for source in (card, default):
        if source is not None and block in source and source[block].scale:
            return float(source[block].scale)
    return 91.188


def fortran_double(value):
    return ('%.17e' % value).replace('e', 'd')


def make_printer(names):
    """A makefile that prints the values of the variables names, once the
    makefiles given before it are read (see make_flags)."""
    lines = ['_me_journal_print:', '\t@:']
    lines += ['$(info @@%s@@$(%s))' % (name, name) for name in names]
    return '\n'.join(lines) + '\n'


def parse_make_print(output, names):
    """The values printed by make_printer: name -> value ('' when absent)."""
    values = dict((name, '') for name in names)
    for line in output.split('\n'):
        match = re.match(r'@@(\w+)@@(.*)$', line)
        if match and match.group(1) in values:
            values[match.group(1)] = match.group(2)
    return values


def make_flags(directory, makefile, names, make='make'):
    """The values of the make variables names after GNU make reads makefile
    in directory (a copy in the work directory: make_printer is written
    next to it). The environment variables of MAKE_ENVIRONMENT are dropped,
    so the defaults of the makefiles apply, as in a plain build."""
    printer = os.path.join(directory, '_me_journal_print.mk')
    with open(printer, 'w') as stream:
        stream.write(make_printer(names))
    environment = dict((key, value) for key, value in os.environ.items()
                       if key not in MAKE_ENVIRONMENT)
    try:
        process = subprocess.run([make, '-s', '-f', makefile, '-f', printer,
                                  '_me_journal_print'], cwd=directory, env=environment,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True)
    except OSError as error:
        raise ReplayError('cannot run %s to read the flags of %s: %s'
                          % (make, os.path.join(directory, makefile), error))
    finally:
        os.remove(printer)
    if process.returncode != 0:
        raise ReplayError('%s could not read %s:\n%s'
                          % (make, os.path.join(directory, makefile), process.stdout[-3000:]))
    return parse_make_print(process.stdout, names)


def _tree_files(directory):
    """The files under directory, build products left out, sorted."""
    paths = []
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        paths += [os.path.join(root, name) for name in sorted(files)
                  if not name.endswith(BUILD_PRODUCTS)]
    return paths


def _digest(paths, texts=()):
    """sha256 of the names and contents of files (a missing file counts as
    such) and of some texts."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(('\0%s\0' % path).encode())
        if os.path.exists(path):
            with open(path, 'rb') as stream:
                digest.update(stream.read())
        else:
            digest.update(b'\0missing\0')
    for text in texts:
        digest.update(('\0%s' % text).encode())
    return digest.hexdigest()


def _compile(command, cwd):
    process = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True)
    return command, process.returncode, process.stdout


def _compile_all(commands, cwd, jobs):
    """Run compile commands in parallel; raise on the first failure."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda command: _compile(command, cwd), commands))
    for command, status, output in results:
        if status != 0:
            text = ' '.join(command)
            if len(text) > 300:
                text = text[:300] + ' ...'
            raise ReplayError('build failed in %s:\n%s\n%s' % (cwd, text, output[-3000:]))


class ReplayBuild(object):
    """The replay program of one reference P directory, one card and one
    precision ('double' or 'quad'), built in its own work directory.

    The flags are those of the reference's makefiles, as GNU make evaluates
    them (make_flags): FFLAGS of Source/make_opts for the P directory files,
    of the MODEL and DHELAS makefiles for those libraries (with the
    OpenMP rules of the reference when it sets openmp=true), and for the
    real matrix elements the recipe of makefile_fks_dir: FFLAGS
    -fno-automatic, or OMP_RECURSIVE_FFLAGS in an OpenMP build. The
    compiler is make_opts' FC unless one is given. The matrix exponential
    of a model with running parameters (Source/RUNNING) is built with the
    flags of its makefile. blocks names the param-card blocks of the
    running parameters, whose scales the program reads. A build is reused
    when the work directory already holds one made from the same reference
    files (by content), card, flags and generated program."""

    def __init__(self, reference, pdir, sectors, card_text, precision, work,
                 compiler=None, jobs=None, blocks=()):
        if precision not in ('double', 'quad'):
            raise ValueError(precision)
        self.reference = reference
        self.pdir = pdir
        self.sectors = collections.OrderedDict(sorted(sectors.items()))
        self.card_text = card_text
        #: the entries the NLO run of the reference compiles differently
        #: from the card (nlo_card_overrides), part of the build's identity
        self.card_overrides = nlo_card_overrides(reference.path, card_text)
        self.blocks = tuple(blocks)
        self.precision = precision
        self.compiler = compiler
        from madgraph.various import misc
        self.jobs = jobs or min(8, misc.available_cores())
        tag = hashlib.sha256(('%s\n%s\n%r' % (reference.path, card_text,
                                               sorted(self.card_overrides.items()))
                              ).encode()).hexdigest()[:10]
        name = os.path.basename(reference.path.rstrip('/'))
        self.root = os.path.join(os.path.abspath(work), '%s_%s' % (name, tag), precision)
        self.source = os.path.join(self.root, 'Source')
        self.pdir_work = os.path.join(self.root, 'SubProcesses', pdir)
        self.executable = os.path.join(self.pdir_work, 'me_journal_replay')
        self.flags = None

    @property
    def extra_flags(self):
        """The flags added to every compilation for this precision."""
        return list(QUAD_FFLAGS) if self.precision == 'quad' else []

    def _default_card(self):
        for name in ('param_card_default.dat', 'param_card.dat'):
            candidate = os.path.join(self.reference.path, 'Cards', name)
            if os.path.exists(candidate):
                return candidate
        return None

    def _source_inputs(self):
        """The reference files the Source build is made from."""
        source = os.path.join(self.reference.path, 'Source')
        paths = [os.path.join(source, name) for name in sorted(os.listdir(source))
                 if name.endswith('.inc') or name == 'make_opts']
        for library in self._libraries(source):
            paths += _tree_files(os.path.join(source, library))
        paths += [os.path.join(self.reference.path, 'Cards', 'ident_card.dat')]
        default = self._default_card()
        if default:
            paths.append(default)
        return paths

    def _pdir_inputs(self):
        """The reference files of the P directory build."""
        reference_pdir = os.path.join(self.reference.path, 'SubProcesses', self.pdir)
        names = [name for name in sorted(os.listdir(reference_pdir))
                 if name.endswith('.inc') and os.path.exists(os.path.join(reference_pdir, name))]
        names += ['splitorders_stuff.f'] + ['matrix_%d.f' % real
                                            for real in sorted(set(self.sectors.values()))]
        return [os.path.join(reference_pdir, name) for name in names]

    @staticmethod
    def _libraries(source):
        """The libraries of the Source directory source that the program
        links: the model, HELAS, and the matrix exponential of the running
        parameters when the model has any."""
        return ['MODEL', 'DHELAS'] + (['RUNNING'] if os.path.isdir(
            os.path.join(source, 'RUNNING')) else [])

    def _check_blocks(self):
        """Refuse running blocks that the reference model does not have."""
        if not self.blocks:
            return
        with open(os.path.join(self.reference.path, 'Source', 'MODEL', 'input.inc')) as stream:
            scales = set(name.lower() for name in
                         re.findall(r'mdl__(\w*)__scale', stream.read(), re.I))
        missing = [block for block in self.blocks if block not in scales]
        if missing or 'RUNNING' not in self._libraries(
                os.path.join(self.reference.path, 'Source')):
            raise ReplayError('the journal has running parameters of the blocks %s, '
                              'which the model of the reference does not run'
                              % ', '.join(missing or self.blocks))

    def build(self):
        """Build the program, unless the same build is already there."""
        self._check_blocks()
        source_digest = _digest(self._source_inputs(), [
            self.card_text, repr(sorted(self.card_overrides.items())),
            ' '.join(self.extra_flags), self.compiler or ''])
        self._build_source(source_digest)
        with open(os.path.join(self.source, 'flags.json')) as stream:
            self.flags = json.load(stream)
        running = ()
        if self.blocks:
            running = running_parameter_names(
                os.path.join(self.reference.path, 'Source', 'MODEL'))
            if not running:
                raise ReplayError('the model of %s evolves no parameter (no C_RUNNING_<k> '
                                  'in Source/MODEL/couplings.f)' % self.reference.path)
        source = generate_replay_source(self.sectors, self.blocks, running=running)
        stamp = _digest(self._pdir_inputs(), [source_digest, source,
                                              json.dumps(self.flags, sort_keys=True)])
        stamp_file = os.path.join(self.pdir_work, 'me_journal_replay.stamp')
        if os.path.exists(self.executable) and os.path.exists(stamp_file):
            with open(stamp_file) as stream:
                if stream.read().strip() == stamp:
                    return self.executable
        self._build_pdir(source)
        with open(stamp_file, 'w') as stream:
            stream.write(stamp + '\n')
        return self.executable

    def _evaluate_flags(self):
        """The compiler and flags of each part, from the reference's
        makefiles (copied into the work directory)."""
        variables = ('FC', 'FFLAGS', 'openmp', 'OMP_RECURSIVE_FFLAGS')
        opts = make_flags(self.source, 'make_opts', variables)
        model = make_flags(os.path.join(self.source, 'MODEL'), 'makefile', variables)
        helas = make_flags(os.path.join(self.source, 'DHELAS'), 'makefile', variables)
        openmp = opts['openmp'].strip() == 'true'
        extra = self.extra_flags

        def split(text):
            return shlex.split(text) + extra

        compiler = self.compiler or opts['FC'].strip() or 'gfortran'
        if openmp:
            matrix = split(opts['OMP_RECURSIVE_FFLAGS'])
            dhelas = split(helas['OMP_RECURSIVE_FFLAGS'])
        else:
            matrix = split(opts['FFLAGS']) + ['-fno-automatic']
            dhelas = split(helas['FFLAGS'])
        flags = collections.OrderedDict([
            ('compiler', compiler), ('openmp', openmp), ('model', split(model['FFLAGS'])),
            ('dhelas', dhelas), ('pdir', split(opts['FFLAGS'])), ('matrix', matrix)])
        if 'RUNNING' in self._libraries(self.source):
            running = make_flags(os.path.join(self.source, 'RUNNING'), 'makefile', variables)
            flags['running'] = split(running['FFLAGS'])
        return flags

    def _build_source(self, digest):
        """Model and HELAS objects, shared by the P directories."""
        done = os.path.join(self.source, 'done')
        if os.path.exists(done):
            with open(done) as stream:
                if stream.read().strip() == digest:
                    return
        reference_source = os.path.join(self.reference.path, 'Source')
        if os.path.isdir(self.source):
            shutil.rmtree(self.source)
        os.makedirs(self.source)
        for name in os.listdir(reference_source):
            if name.endswith('.inc') or name == 'make_opts':
                _copy(os.path.join(reference_source, name), self.source)
        for library in self._libraries(reference_source):
            shutil.copytree(os.path.join(reference_source, library),
                            os.path.join(self.source, library), symlinks=False)
        flags = self._evaluate_flags()
        with open(os.path.join(self.source, 'flags.json'), 'w') as stream:
            json.dump(flags, stream, indent=1)
        compiler = flags['compiler']
        model = os.path.join(self.source, 'MODEL')
        need_mp = os.path.exists(os.path.join(model, 'mp_coupl.inc'))
        with open(os.path.join(self.source, 'param_card.inc'), 'w') as stream:
            stream.write(write_param_card_inc(
                self.card_text, os.path.join(self.reference.path, 'Cards', 'ident_card.dat'),
                os.path.join(model, 'input.inc'), self._default_card(), need_mp,
                self.card_overrides))
        # MODEL: the objects of makeinc.inc; coupl.f90 is fixed form, and
        # flavor_couplings.f defines the module the others use.
        objects = self._model_objects()
        sources = [_source_of(model, os.path.basename(obj)) for obj in objects]

        def model_command(name):
            extra = ['-ffixed-form'] if name == 'coupl.f90' else []
            return [compiler] + flags['model'] + extra + ['-c', name]

        first = [name for name in ('flavor_couplings.f', 'coupl.f90') if name in sources]
        for name in first:
            _compile_all([model_command(name)], model, 1)
        _compile_all([model_command(name) for name in sources if name not in first],
                     model, self.jobs)
        # HELAS: aloha_functions.f (module ALOHA_OBJECT), then the tree
        # routines; the MP_ ones are only for the loops.
        helas = os.path.join(self.source, 'DHELAS')
        command = [compiler] + flags['dhelas'] + ['-I../MODEL', '-c']
        _compile_all([command + ['aloha_functions.f']], helas, 1)
        routines = sorted(name for name in os.listdir(helas)
                          if name.endswith('.f') and name != 'aloha_functions.f'
                          and not name.startswith('MP_'))
        _compile_all([command + [name] for name in routines], helas, self.jobs)
        if 'running' in flags:
            running = os.path.join(self.source, 'RUNNING')
            _compile_all([[compiler] + flags['running']
                          + ['-c', _source_of(running, os.path.basename(obj))]
                          for obj in self._library_objects('RUNNING', 'makefile')],
                         running, self.jobs)
        with open(done, 'w') as stream:
            stream.write(digest + '\n')

    def _build_pdir(self, source):
        if os.path.isdir(self.pdir_work):
            shutil.rmtree(self.pdir_work)
        os.makedirs(self.pdir_work)
        for path in self._pdir_inputs():
            _copy(path, self.pdir_work)
        with open(os.path.join(self.pdir_work, 'me_journal_replay.f'), 'w') as stream:
            stream.write(source)
        flags = self.flags
        compiler = flags['compiler']
        reals = sorted(set(self.sectors.values()))
        includes = ['-I.', '-I../../Source/MODEL', '-I../../Source/DHELAS']
        cwd = self.pdir_work
        _compile_all([[compiler] + flags['pdir'] + includes + ['-c', 'me_journal_replay.f']],
                     cwd, 1)
        commands = [[compiler] + flags['pdir'] + includes + ['-c', 'splitorders_stuff.f']]
        commands += [[compiler] + flags['matrix'] + includes + ['-c', 'matrix_%d.f' % real]
                     for real in reals]
        _compile_all(commands, cwd, self.jobs)
        helas = os.path.join(self.source, 'DHELAS')
        objects = (['me_journal_replay.o', 'splitorders_stuff.o']
                   + ['matrix_%d.o' % real for real in reals]
                   + [os.path.join(helas, name) for name in sorted(os.listdir(helas))
                      if name.endswith('.o')]
                   + self._model_objects())
        if 'running' in flags:
            objects += self._library_objects('RUNNING', 'makefile')
        _compile_all([[compiler] + flags['pdir'] + ['-o', 'me_journal_replay'] + objects],
                     cwd, 1)

    def _model_objects(self):
        return self._library_objects('MODEL', 'makeinc.inc')

    def _library_objects(self, library, makefile):
        """The objects of a library of the Source copy, as its makefile
        lists them in its MODEL variable."""
        directory = os.path.join(self.source, library)
        with open(os.path.join(directory, makefile)) as stream:
            objects = re.search(r'^MODEL\s*=(.*)$', stream.read(), re.M).group(1).split()
        return [os.path.join(directory, obj) for obj in objects]

    def run(self, entries, fresh=False, running=None):
        """Evaluate (request, mapping) entries in one run, with the running
        constants of their journals (running_key). Return, per entry, a
        dict mapping the coupling powers (tuple, in the reference's order
        names) to the value: a float for the double build, a Decimal for
        the quadruple one."""
        blocks = tuple(block for block, _ in running[1]) if running is not None else ()
        if blocks != self.blocks:
            raise ReplayError('the replay program of %s reads the blocks %s, not %s'
                              % (self.pdir, self.blocks, blocks))
        run = os.path.join(self.root, 'run_%s' % self.pdir)
        if not os.path.isdir(run):
            os.makedirs(run)
        with open(os.path.join(run, 'param_card.dat'), 'w') as stream:
            stream.write(self.card_text)
        ident = os.path.join(self.reference.path, 'Cards', 'ident_card.dat')
        if os.path.exists(ident):
            _copy(ident, run)
        with open(os.path.join(run, 'replay_in.txt'), 'w') as stream:
            stream.write(replay_input(entries, fresh, running))
        process = subprocess.run([self.executable], cwd=run, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, universal_newlines=True)
        if process.returncode != 0:
            raise ReplayError('the replay program of %s (%s) failed:\n%s'
                              % (self.pdir, self.precision, process.stdout[-3000:]))
        with open(os.path.join(run, 'replay_out.txt')) as stream:
            results = parse_replay_output(stream, self.precision == 'quad')
        if len(results) != len(entries):
            raise ReplayError('the replay program of %s returned %d results for %d requests'
                              % (self.pdir, len(results), len(entries)))
        return results


def replay_input(entries, fresh=False, running=None):
    """The input of the replay program (replay_in.txt, see
    me_journal_replay.f) for (request, mapping) entries whose journals have
    the running constants running (running_key)."""
    nf, blocks = running if running is not None else (0, ())
    lines = ['%d %d %d %d' % (len(entries), 1 if fresh else 0, nf, len(blocks))]
    lines += [encode_real(g0) for _, g0 in blocks]
    for request, mapping in entries:
        momenta = permute_momenta(request.momenta, mapping.perm)
        values = [request.g, request.e,
                  request.mur if request.mur is not None else 0.,
                  request.ge if request.ge is not None else 0.] + list(momenta)
        digits = struct.pack('>%dd' % len(values), *values).hex().upper()
        # ge = 0: the model set no extra scale, the parameters keep their
        # param-card values (AT_CARD of me_journal_replay.f)
        has_ge = 0 if request.ge is None else (2 if request.ge == 0. else 1)
        lines.append('%8d %d %d %s' % (
            mapping.sector, 0 if request.mur is None else 1, has_ge,
            ' '.join(digits[i:i + 16] for i in range(0, len(digits), 16))))
    return '\n'.join(lines) + '\n'


def _copy(path, directory):
    shutil.copy(path, os.path.join(directory, os.path.basename(path)))


def _source_of(directory, obj):
    stem = obj[:-2]
    for extension in ('.f', '.f90', '.F', '.F90'):
        if os.path.exists(os.path.join(directory, stem + extension)):
            return stem + extension
    raise ReplayError('%s: no source for %s' % (directory, obj))


def parse_replay_output(lines, exact=False):
    """Read replay_out.txt: a list, per request, of {orders tuple: value}.
    exact gives Decimal values (quadruple precision), else floats. A result
    that is not a number is {NAN_KEY: nan}."""
    convert = decimal.Decimal if exact else float
    results = []
    current = None
    remaining = 0
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        if remaining == 0:
            if tokens[0] != 'R':
                raise ReplayError('unexpected replay output line: %r' % line)
            current = {}
            if len(tokens) > 3 and tokens[3] == '1':
                current[NAN_KEY] = convert('nan')
            results.append(current)
            remaining = int(tokens[2])
            continue
        current[tuple(int(token) for token in tokens[1:-1])] = convert(tokens[-1])
        remaining -= 1
    return results


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

#: The key of a result that is not a number.
NAN_KEY = ('nan',)


def has_nan(values):
    """Whether a result {orders: value} holds a value that is not a number."""
    return any(value != value for value in values.values())


def mg7_values(request, names, kept=None):
    """The local values of a request as {orders tuple: value}, the tuple in
    the order of names, the split orders of the reference (a coupling missing
    in the manifest has power 0; a manifest coupling with a nonzero power
    that the reference does not split is an error). With kept (NLO_ORDERS,
    in the order of names), only the values whose powers are all within it:
    the driver drops the others, which the libraries compute when the
    process has orders above those of the run."""
    local_orders = request.journal.local_orders(request)
    if len(local_orders) != len(request.local):
        raise JournalError('%s: request %d has %d local values, its row %d has %d orders'
                           % (request.journal.path, request.id, len(request.local),
                              request.row, len(local_orders)))
    values = {}
    for orders, value in zip(local_orders, request.local):
        missing = [name for name, power in orders.items() if power and name not in names]
        if missing:
            raise ReplayError('the coupling orders %s of %s are not split orders of the '
                              'reference (%s)' % (', '.join(missing), request.journal.path,
                                                  ', '.join(names)))
        key = tuple(orders.get(name, 0) for name in names)
        if not within(key, kept):
            continue
        values[key] = values.get(key, 0.) + value
    return values


def within(key, kept):
    """Whether the coupling powers key are all within kept (None: any)."""
    return kept is None or key == NAN_KEY or all(power <= limit
                                                 for power, limit in zip(key, kept))


def kept_reference(values, kept):
    """The reference values {orders: value} within kept (mg7_values)."""
    return dict((key, value) for key, value in values.items() if within(key, kept))


def compare(values, reference, tolerance=DEFAULT_TOLERANCE, floor=ABSOLUTE_FLOOR):
    """Compare {orders: value} with the reference {orders: value}.

    Return (passed, relative, scale): scale = max_k |ref_k|, a component
    passes when |a - b| <= floor + tolerance * scale (a component missing
    on one side is zero there; floor is ABSOLUTE_FLOOR by default), and
    relative = max_k max(0, |a_k - b_k| - floor) / scale is the relative
    difference beyond the absolute floor (0 when within it, infinity when
    scale is 0 and a difference exceeds it). So a request passes exactly
    when relative <= tolerance, and the counters of the relative
    difference never count a request that the floor lets pass. A value
    that is not a number fails, unless both sides are not a number
    (relative 0: the evaluators agree that the point cannot be evaluated)."""
    nan_values, nan_reference = has_nan(values), has_nan(reference)
    if nan_values or nan_reference:
        both = nan_values and nan_reference
        return both, 0. if both else float('inf'), float('nan')
    scale = max([abs(value) for value in reference.values()] or [0.])
    excess = 0.
    for key in set(values) | set(reference):
        difference = abs(values.get(key, 0.) - reference.get(key, 0.)) - floor
        if difference != difference:       # inf - inf
            excess = float('inf')
        elif difference > excess:
            excess = difference
    if excess == 0:
        relative = 0.
    elif scale == 0:
        relative = float('inf')
    else:
        relative = float(excess / scale)
    return relative <= tolerance, relative, float(scale)


def quad_distance(values, quad):
    """max_k |a_k - q_k| / max_k |q_k|, in Decimal arithmetic (infinity
    for a value that is not a number)."""
    if has_nan(values) or has_nan(quad):
        return float('inf')
    zero = decimal.Decimal(0)
    keys = set(values) | set(quad)
    scale = max([abs(value) for value in quad.values()] or [zero])
    worst = max([abs(_DECIMAL.subtract(decimal.Decimal(values.get(key, 0.)),
                                       quad.get(key, zero))) for key in keys] or [zero])
    if worst == 0:
        return 0.
    if scale == 0:
        return float('inf')
    return float(_DECIMAL.divide(worst, scale))


def card_masses(card_text):
    """|PDG| -> mass of the BLOCK MASS of a param card (the masses of the
    model's massless particles are not in the block)."""
    masses = {}
    block = None
    for line in card_text.split('\n'):
        tokens = line.split('#', 1)[0].split()
        if not tokens:
            continue
        if tokens[0].lower() in ('block', 'decay'):
            block = tokens[1].lower() if tokens[0].lower() == 'block' and len(tokens) > 1 \
                else None
            continue
        if block == 'mass' and len(tokens) >= 2:
            try:
                masses[abs(int(tokens[0]))] = float(tokens[1].replace('d', 'e')
                                                    .replace('D', 'e'))
            except ValueError:
                continue
    return masses


def leg_masses(identity, masses):
    """The mass of each leg of a process identity, from |PDG| -> mass (0
    for a PDG that is not there)."""
    return [masses.get(abs(leg[0]), 0.) for leg in freeze(identity)[1]]


#: A leg whose |p^2 - m^2| exceeds this fraction of E^2 + |p|^2 is not on
#: the mass shell of the card (its mass is unknown to the replay): its term
#: of input_inconsistency is then the binary64 rounding bound of p^2.
OFF_SHELL_LIMIT = 1e-12
#: |delta(p^2)| from rounding the four components of a leg to binary64 is
#: at most about 2^-52 (E^2 + |p|^2); twice that is taken.
ROUNDING_BOUND = fractions.Fraction(1, 2 ** 51)


def input_inconsistency(momenta, nincoming=2, masses=None):
    """How far the binary64 momenta of a request are from a physical point,
    relative to its smallest invariant: (|sum of incoming - outgoing| *
    E_max + max_i |p_i^2 - m_i^2|) / min_{i<j} |2 p_i.p_j|, in exact
    arithmetic. masses are the leg masses (all 0 when not given). A leg
    that is further than OFF_SHELL_LIMIT from its mass shell has a mass the
    replay does not know (a massive particle missing from the card): its
    term is then bounded by the binary64 rounding of p^2 (ROUNDING_BOUND),
    so that an unknown mass never inflates the result. Near a soft or
    collinear limit, rounding the momenta to binary64 already moves the
    matrix element by about this much (relatively), times a number of order
    one to a hundred: no evaluator, quadruple precision included, is more
    accurate than that. At an ordinary point it is about 1e-16."""
    legs = [[fractions.Fraction(x) for x in momenta[4 * i:4 * i + 4]]
            for i in range(len(momenta) // 4)]
    if masses is None:
        masses = [0.] * len(legs)

    def dot(a, b):
        return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]

    def off_shell(leg, mass):
        norm = leg[0] ** 2 + leg[1] ** 2 + leg[2] ** 2 + leg[3] ** 2
        value = abs(dot(leg, leg) - fractions.Fraction(mass) ** 2)
        if value > OFF_SHELL_LIMIT * norm:
            return ROUNDING_BOUND * norm
        return value

    total = [sum(leg[mu] for leg in legs[:nincoming]) - sum(leg[mu] for leg in legs[nincoming:])
             for mu in range(4)]
    violation = (max(abs(x) for x in total) * max(leg[0] for leg in legs)
                 + max(off_shell(leg, mass) for leg, mass in zip(legs, masses)))
    smallest = min(abs(2 * dot(legs[i], legs[j]))
                   for i in range(len(legs)) for j in range(i + 1, len(legs)))
    if violation == 0:
        return 0.
    if smallest == 0:
        return float('inf')
    return float(violation / smallest)


def quad_verdict(distance_mg7, distance_fortran, inconsistency=0.,
                 tolerance=DEFAULT_TOLERANCE):
    """The verdict of a failing request from the distances of both doubles
    to the quadruple-precision value and the input inconsistency of the
    point (see the module documentation). A Fortran double that is not a
    number (distance infinity) explains nothing: mg7 is then judged against
    the quadruple value and the inconsistency alone."""
    if distance_mg7 <= tolerance:
        return VERDICT_FORTRAN_OFF
    bound = INCONSISTENCY_FACTOR * inconsistency
    if distance_fortran < float('inf'):
        bound = max(bound, QUAD_FACTOR * distance_fortran)
    if distance_mg7 <= bound:
        return VERDICT_CONDITIONING
    return VERDICT_MG7_OFF


class Tally(object):
    """Counters of one FKS row or one P directory."""

    def __init__(self, label, worst=DEFAULT_WORST):
        self.label = label
        self.requests = 0
        self.failed = 0
        self.nan = 0
        #: requests compared against the absolute floor rather than the
        #: tolerance (floor > tolerance * max_k |ref_k|)
        self.floored = 0
        self.worst_relative = 0.
        self.above = [0] * len(THRESHOLDS)
        self.verdicts = collections.Counter()
        self._keep = worst
        self._worst = []
        self._count = 0

    def add(self, relative, passed, record=None, nan=False, floored=False):
        """Count a request; record (a dict, or a function that makes it
        when it is needed) is kept if the request is among the worst."""
        self.requests += 1
        if not passed:
            self.failed += 1
        if nan:
            self.nan += 1
        if floored:
            self.floored += 1
        self.worst_relative = max(self.worst_relative, relative)
        for index, threshold in enumerate(THRESHOLDS):
            if relative > threshold:
                self.above[index] += 1
        if record is None or relative <= 0 or not self._keep:
            return
        self._count += 1
        if len(self._worst) == self._keep and (relative, -self._count) <= self._worst[0][:2]:
            return
        item = (relative, -self._count, record() if callable(record) else record)
        if len(self._worst) < self._keep:
            heapq.heappush(self._worst, item)
        else:
            heapq.heapreplace(self._worst, item)

    @property
    def worst(self):
        return [item[2] for item in sorted(self._worst, reverse=True)]

    def as_dict(self):
        return collections.OrderedDict([
            ('label', self.label), ('requests', self.requests), ('failed', self.failed),
            ('nan', self.nan), ('floored', self.floored),
            ('worst_relative', self.worst_relative),
            ('above', collections.OrderedDict(('%g' % threshold, count) for threshold, count
                                              in zip(THRESHOLDS, self.above))),
            ('quad_verdicts', dict(self.verdicts)), ('worst', self.worst)])


# --------------------------------------------------------------------------
# The replay
# --------------------------------------------------------------------------

def row_label(journal, row):
    entry = journal.row(row)
    return '%s row %d (%s)' % (journal.manifest.get('process_id', '?'), row,
                               ' '.join(str(pdg) for pdg in entry.get('pdgs', [])))


class _Lazy(object):
    """A value made at the first call and shared afterwards."""

    def __init__(self, make, *arguments):
        self._make = make
        self._arguments = arguments
        self._value = None

    def __call__(self):
        if self._value is None:
            self._value = self._make(*self._arguments)
        return self._value


def nincoming(identity):
    """The number of incoming legs of a process identity."""
    return sum(1 for leg in identity[1] if not leg[1])


def _listed(values, convert=float):
    """A result {orders: value} as a sorted list of [orders, value]."""
    return [[list(key), convert(value)] for key, value in sorted(values.items(), key=str)]


def _record(request, mapping, values, reference, relative, names, legs):
    """What the summary keeps of a request: values, momenta (in the leg
    order of the journal) and the input inconsistency of the point (legs:
    the number of incoming legs and the leg masses)."""
    return collections.OrderedDict([
        ('journal', request.journal.path), ('id', request.id), ('row', request.row),
        ('relative', relative), ('reference_pdir', mapping.pdir),
        ('reference_sector', mapping.sector), ('perm', mapping.perm),
        ('orders', names),
        ('mg7', _listed(values)), ('fortran', _listed(reference)),
        ('inconsistency', input_inconsistency(request.momenta, *legs)),
        ('g', request.g), ('mur', request.mur), ('ge', request.ge),
        ('momenta', [list(leg) for leg in request.legs()]),
        ('momenta_hex', [[encode_real(x) for x in leg] for leg in request.legs()])])


def replay(reference_path, journal_paths, quad=False, tolerance=DEFAULT_TOLERANCE,
           work=None, max_requests=None, quad_sample=DEFAULT_QUAD_SAMPLE,
           worst=DEFAULT_WORST, log=print, floor=ABSOLUTE_FLOOR):
    """Replay the journals in the reference; return the summary dict (its
    'status' is the exit status)."""
    reference = load_reference(reference_path)
    journals = [read_journal(path, max_requests) for path in journal_paths]
    if work is None:
        work = tempfile.mkdtemp(prefix='me_journal_replay_')
    work = os.path.abspath(work)
    groups, unmapped, rows = map_requests(journals, reference)
    cards = dict((card_key(journal.card), journal.card) for journal in journals)

    summary = collections.OrderedDict()
    summary['reference'] = reference.path
    summary['journals'] = [collections.OrderedDict([
        ('path', journal.path), ('requests', len(journal.requests)),
        ('process_id', journal.manifest.get('process_id')),
        ('skipped', dict(journal.skipped))]) for journal in journals]
    summary['tolerance'] = tolerance
    summary['absolute_floor'] = floor
    summary['work'] = work
    summary['mapping'] = [collections.OrderedDict([
        ('journal', path), ('row', row), ('flav', flav),
        ('mapping', mapping.as_dict() if mapping else None)])
        for (path, row, flav), mapping in rows.items()]
    summary['unmapped'] = len(unmapped)

    row_tallies = collections.OrderedDict()
    pdir_tallies = collections.OrderedDict()
    masses = dict((journal.path, card_masses(journal.card)) for journal in journals)
    legs_of = {}

    def leg_data(request):
        """(number of incoming legs, leg masses) of a request's process."""
        key = (request.journal.path, request.row, request.flav)
        if key not in legs_of:
            identity = request.journal.request_identity(request)
            legs_of[key] = (nincoming(identity),
                            leg_masses(identity, masses[request.journal.path]))
        return legs_of[key]

    quad_records = []
    for (pdir, card, running), entries in groups.items():
        names = reference.order_names[pdir]
        kept = reference.nlo_orders.get(pdir)
        sectors = dict((mapping.sector, mapping.real) for _, mapping in entries)
        blocks = tuple(block for block, _ in running[1]) if running else ()
        log('%s: %d requests, sectors %s%s' % (
            pdir, len(entries), ' '.join(str(s) for s in sorted(sectors)),
            ', running blocks %s (nf %d)' % (' '.join(blocks), running[0]) if running else ''))
        build = ReplayBuild(reference, pdir, sectors, cards[card], 'double', work,
                            blocks=blocks)
        build.build()
        results = [kept_reference(result, kept)
                   for result in build.run(entries, running=running)]
        pdir_tally = pdir_tallies.setdefault(pdir, Tally(pdir, worst))
        failing = []
        passing = []
        for index, ((request, mapping), fortran) in enumerate(zip(entries, results)):
            journal = request.journal
            values = mg7_values(request, names, kept)
            passed, relative, scale = compare(values, fortran, tolerance, floor)
            key = (journal.manifest.get('process_id'), request.row)
            if key not in row_tallies:
                row_tallies[key] = Tally(row_label(journal, request.row), worst)
            legs = leg_data(request)
            record = _Lazy(_record, request, mapping, values, fortran, relative, names, legs)
            nan = has_nan(values) or has_nan(fortran)
            floored = floor > tolerance * scale
            row_tallies[key].add(relative, passed, record, nan, floored)
            pdir_tally.add(relative, passed, record, nan, floored)
            if not passed:
                failing.append(index)
            elif not nan:
                # a request that is not a number on both sides says nothing
                # about precision: it is not in the quadruple sample
                passing.append(index)
        if not quad:
            continue
        sample = passing[::max(1, len(passing) // quad_sample)][:quad_sample] \
            if quad_sample else []
        chosen = failing + sample
        if not chosen:
            continue
        log('%s: %d failing and %d passing requests in quadruple precision'
            % (pdir, len(failing), len(sample)))
        quad_build = ReplayBuild(reference, pdir, sectors, cards[card], 'quad', work,
                                 blocks=blocks)
        quad_build.build()
        quad_results = [kept_reference(result, kept) for result in
                        quad_build.run([entries[index] for index in chosen], fresh=True,
                                       running=running)]
        for number, (index, exact) in enumerate(zip(chosen, quad_results)):
            request, mapping = entries[index]
            journal = request.journal
            values = mg7_values(request, names, kept)
            fortran = results[index]
            distance_mg7 = quad_distance(values, exact)
            distance_fortran = quad_distance(fortran, exact)
            inconsistency = input_inconsistency(request.momenta, *leg_data(request))
            failed = number < len(failing)
            if not failed:
                verdict = 'passed'
            elif has_nan(exact):
                verdict = VERDICT_QUAD_NAN
            else:
                verdict = quad_verdict(distance_mg7, distance_fortran, inconsistency,
                                       tolerance)
            if failed:
                key = (journal.manifest.get('process_id'), request.row)
                row_tallies[key].verdicts[verdict] += 1
                pdir_tally.verdicts[verdict] += 1
            quad_records.append(collections.OrderedDict([
                ('journal', journal.path), ('id', request.id),
                ('row', request.row), ('pdir', pdir), ('failed', failed),
                ('verdict', verdict), ('mg7_to_quad', distance_mg7),
                ('fortran_to_quad', distance_fortran), ('inconsistency', inconsistency),
                ('quad', _listed(exact, str))]))

    summary['rows'] = [tally.as_dict() for tally in row_tallies.values()]
    summary['pdirs'] = [tally.as_dict() for tally in pdir_tallies.values()]
    summary['quad'] = quad_records
    failed = sum(tally.failed for tally in pdir_tallies.values())
    if quad:
        unexplained = sum(count for tally in pdir_tallies.values()
                          for verdict, count in tally.verdicts.items()
                          if verdict not in EXPLAINED)
    else:
        unexplained = failed
    summary['failed'] = failed
    summary['unexplained'] = unexplained
    summary['status'] = 1 if (unmapped or unexplained) else 0
    return summary


def format_summary(summary):
    """A readable text summary."""
    lines = ['ME journal replay against %s (tolerance %g, absolute floor %g)'
             % (summary['reference'], summary['tolerance'], summary['absolute_floor'])]
    for journal in summary['journals']:
        skipped = ', '.join('%s: %d' % item for item in sorted(journal['skipped'].items()))
        lines.append('  %s: %d requests%s' % (journal['path'], journal['requests'],
                                              ' (skipped %s)' % skipped if skipped else ''))
    lines.append('Mapping (journal row -> reference P directory, sector):')
    for entry in summary['mapping']:
        mapping = entry['mapping']
        target = ('%(pdir)s sector %(sector)d real %(real)d' % mapping
                  + ('' if mapping['exact'] else ' legs %s' % mapping['perm'])) \
            if mapping else 'NOT MAPPED'
        lines.append('  %s row %d flav %d -> %s' % (os.path.basename(entry['journal']),
                                                   entry['row'], entry['flav'], target))
    header = '%-36s %8s %7s %4s %7s %9s' % ('', 'requests', 'failed', 'nan', 'floored',
                                            'worst rel') + \
        ''.join(' %6s' % ('>%g' % threshold) for threshold in THRESHOLDS) + '  quad verdicts'
    for title, key in (('Per FKS row', 'rows'), ('Per reference P directory', 'pdirs')):
        lines.append(title + ':')
        lines.append(header)
        for tally in summary[key]:
            verdicts = ', '.join('%s %d' % item for item in sorted(tally['quad_verdicts'].items()))
            lines.append('%-36s %8d %7d %4d %7d %9.2e' % (
                tally['label'][:36], tally['requests'], tally['failed'], tally['nan'],
                tally['floored'], tally['worst_relative'])
                + ''.join(' %6d' % count for count in tally['above'].values())
                + '  ' + verdicts)
    if summary['quad']:
        lines.append('Quadruple precision: relative distance of each double to the quadruple '
                     'value, and input inconsistency of the point (maxima per verdict):')
        counts = collections.Counter(record['verdict'] for record in summary['quad'])
        for verdict in sorted(counts):
            records = [record for record in summary['quad'] if record['verdict'] == verdict]
            lines.append('  %-13s %6d  mg7 %.2e, Fortran %.2e, inconsistency %.2e' % (
                verdict, len(records), max(record['mg7_to_quad'] for record in records),
                max(record['fortran_to_quad'] for record in records),
                max(record['inconsistency'] for record in records)))
        bad = [record for record in summary['quad']
               if record['failed'] and record['verdict'] not in EXPLAINED]
        for record in sorted(bad, key=lambda record: -record['mg7_to_quad'])[:6]:
            lines.append('  not explained: %s #%d row %d: mg7 %.2e, Fortran %.2e, '
                         'inconsistency %.2e' % (
                             os.path.basename(record['journal']), record['id'], record['row'],
                             record['mg7_to_quad'], record['fortran_to_quad'],
                             record['inconsistency']))
    worst = [record for tally in summary['pdirs'] for record in tally['worst'][:3]]
    if worst:
        lines.append('Worst requests:')
        for record in sorted(worst, key=lambda record: -record['relative'])[:6]:
            lines.append('  %s #%d row %d: rel %.3e (inconsistency %.2e), mg7 %s, Fortran %s'
                         % (os.path.basename(record['journal']), record['id'], record['row'],
                            record['relative'], record['inconsistency'], record['mg7'],
                            record['fortran']))
            lines.append('    p = %s' % ', '.join('(%s)' % ', '.join('%.10g' % x for x in leg)
                                                  for leg in record['momenta']))
    lines.append('Unmapped requests: %d; failed: %d; not explained: %d; exit status %d'
                 % (summary['unmapped'], summary['failed'], summary['unexplained'],
                    summary['status']))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command')
    command = commands.add_parser('replay', help='replay journals in a Fortran output')
    command.add_argument('reference', help='an output --me_exporter=fortran of the process')
    command.add_argument('journals', nargs='+', help='me_journal_<pid>.txt files')
    command.add_argument('--quad', action='store_true',
                         help='evaluate failing and sampled requests in quadruple precision')
    command.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE)
    command.add_argument('--absolute-floor', type=float, default=ABSOLUTE_FLOOR,
                         help='absolute part of the comparison bound; the requests whose '
                         'largest reference value is below floor/tolerance are counted '
                         'as "floored" (lower it for matrix elements of high multiplicity)')
    command.add_argument('--json', help='write the summary as JSON to this file')
    command.add_argument('--work', help='work directory, kept: a build is reused when '
                         'the reference files it was made from (by content), the card, '
                         'the flags and the sectors are unchanged')
    command.add_argument('--max-requests', type=int, help='requests read per journal')
    command.add_argument('--quad-sample', type=int, default=DEFAULT_QUAD_SAMPLE,
                         help='passing requests per P directory checked in quad')
    command.add_argument('--worst', type=int, default=DEFAULT_WORST,
                         help='worst requests kept per row and P directory')
    args = parser.parse_args(argv)
    if args.command != 'replay':
        parser.print_help()
        return 2
    try:
        summary = replay(args.reference, args.journals, quad=args.quad,
                         tolerance=args.tolerance, work=args.work,
                         max_requests=args.max_requests, quad_sample=args.quad_sample,
                         worst=args.worst, log=lambda text: print(text, file=sys.stderr),
                         floor=args.absolute_floor)
    except (JournalError, ReplayError) as error:
        print('ERROR: %s' % error, file=sys.stderr)
        return 2
    print(format_summary(summary))
    if args.json:
        with open(args.json, 'w') as stream:
            json.dump(summary, stream, indent=1)
            stream.write('\n')
    return summary['status']


if __name__ == '__main__':
    sys.exit(main())
