"""Inventory of the generated Fortran matrix-element code of an NLO output.

Phase 3e of dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md removes
the generated Fortran matrix elements from ``output --me_exporter=mg7``
(gate G7). This module reads an output tree, without compiling it, and
lists:

* the generated Fortran files that hold matrix-element code, by kind
  (real, Born, virtual, ...), with the shared HELAS and model libraries;
* the run-time call edges from the rest of the Fortran code (FKS driver,
  MINT, provider glue) into those files, and the executables that reach
  each edge.

Each executable of a P directory is followed from its PROGRAM unit through
the objects and libraries of its link line, which GNU make evaluates from
the generated makefile. Without make, every executable is followed through
every Fortran file of the P directory and of the libraries, which can only
add edges.

The call graph is static and conservative. A routine passed as an argument
or named in an EXTERNAL statement counts as called, and a call on a fallback
branch is an edge like any other: G7 asks that the output calls no Fortran
matrix element, not that it rarely does.

Command line::

    python -m madgraph.various.fortran_me_inventory OUTPUT [--json] [--edges]
"""

import collections
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile


# --------------------------------------------------------------------------
# Kinds of files
# --------------------------------------------------------------------------

#: Kinds whose files are matrix-element code: G7 asks that an mg7 output
#: reaches none of them. ``helas`` is the generated ALOHA library.
#: ``virtual_glue`` holds no matrix-element arithmetic, but it is generated
#: MadLoop code that Phase 3e lists (its "Reduction calls" row) until Phase
#: 3d step 0 decides whether it stays.
ME_KINDS = ('real', 'born', 'born_colour', 'extra_cnt',
            'ew_sudakov', 'virtual', 'virtual_glue', 'helas')

#: Kinds reported beside them that are not matrix elements: the template
#: HELAS wave functions and kinematic helpers (aloha_functions.f), the
#: model library, which also sets the parameters the driver needs, and the
#: glue of the native Born library (``born_glue``: requests, model state,
#: contexts, the Born facades of an mg7 output and the adapters of its
#: MadMatrix Born libraries).
SUPPORT_KINDS = ('helas_functions', 'model', 'born_glue')

REPORTED_KINDS = ME_KINDS + SUPPORT_KINDS

#: (pattern, kind) in order: the first match wins. Patterns are matched one
#: path segment at a time with fnmatch (``**`` matches any number of
#: segments) against the path relative to the output root, with every P
#: directory written as ``P*`` and every MadLoop directory as ``V*``.
#: Files that match no pattern are driver code (kind ``driver``).
CLASSIFICATION = (
    # MadLoop: the generated calls of the reduction libraries and MadLoop's
    # run-time machinery (parameters, return codes, the PS-point
    # improvement of the rescue)
    ('SubProcesses/P*/V*/loop_CT_calls_*.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/mp_loop_CT_calls_*.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/*_interface.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/loop_num.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/MadLoopCommons.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/MadLoopParamReader.f', 'virtual_glue'),
    ('SubProcesses/P*/V*/improve_ps.f', 'virtual_glue'),
    # MadLoop virtual: the numerator, its quadruple-precision twin and
    # MadLoop's own Born
    ('SubProcesses/P*/V*/**', 'virtual'),
    # Real emission
    ('SubProcesses/P*/matrix_*.f', 'real'),
    # Born and its colour- and charge-linked, spin-correlated forms
    ('SubProcesses/P*/born.f', 'born'),
    ('SubProcesses/P*/born_hel.f', 'born'),
    ('SubProcesses/P*/b_sf_[0-9][0-9][0-9].f', 'born_colour'),
    ('SubProcesses/P*/sborn_sf.f', 'born_colour'),
    # The native Born library (libmc_born_support). A provider of an
    # --me_exporter=fortran output has a private copy of its Born
    # (matrix.f), with the HELAS and model routines it calls (deps/); one of
    # an --me_exporter=mg7 output only the adapter of its MadMatrix Born
    # library. The adapters, the helicity sampler and order tables, the
    # contexts, the dispatcher, its types and library loader, and the glue
    # of each P directory (born_support.f, and the Born facades of an mg7
    # output, born_facades.f) are no matrix element.
    ('Source/BornSupport/p*/matrix.f', 'born'),
    ('Source/BornSupport/deps/**', 'born'),
    ('Source/BornSupport/**', 'born_glue'),
    ('SubProcesses/P*/born_support.f', 'born_glue'),
    ('SubProcesses/P*/born_facades.f', 'born_glue'),
    # Extra counterterms
    ('SubProcesses/P*/born_cnt_*.f', 'extra_cnt'),
    ('SubProcesses/P*/extra_cnt_wrapper.f', 'extra_cnt'),
    # EW Sudakov matrix elements (ewsudakov_functions*.f are templates)
    ('SubProcesses/P*/ewsudakov_me_*.f', 'ew_sudakov'),
    ('SubProcesses/P*/ewsudakov_goldstone_me_*.f', 'ew_sudakov'),
    ('SubProcesses/P*/numder_ewsudakov_goldstone_me_*.f', 'ew_sudakov'),
    ('SubProcesses/P*/ewsudakov_wrapper.f', 'ew_sudakov'),
    # Shared libraries
    ('Source/DHELAS/aloha_functions.f', 'helas_functions'),
    ('Source/DHELAS/*', 'helas'),
    ('Source/MODEL/*', 'model'),
)

#: Executables of an FKS P directory and the template that holds their
#: PROGRAM unit, for the report when make cannot list the link lines.
PROGRAM_FILES = {
    'driver_mintFO.f': 'madevent_mintFO',
    'driver_mintMC.f': 'madevent_mintMC',
    'check_poles.f': 'check_poles',
    'test_soft_col_limits.f': 'test_soft_col_limits',
    'symmetry_fks_v3.f': 'gensym',
    'reweight_xsec_events.f': 'reweight_xsec_events',
    'check_sudakov.f': 'check_sudakov',
    'check_sudakov_angle2.f': 'check_sudakov_angle2',
    'sa_ewsudakov.f': 'ewsudakov_sa',
    'check_sa_fks.f': 'check_fks',
}

#: The executables a run uses: aMC@NLO's compile and launch steps.
RUN_EXECUTABLES = ('madevent_mintFO', 'madevent_mintMC', 'gensym',
                   'check_poles', 'test_soft_col_limits',
                   'reweight_xsec_events')

#: Libraries of a link line and the Fortran sources they hold, relative to
#: the output root; a directory ending in ``/**`` is searched recursively.
#: ``None``: an external library or C++ code, never generated Fortran
#: matrix elements. A library absent from this table is reported as unknown.
LIBRARY_SOURCES = {
    'dhelas': ['Source/DHELAS'],
    'model': ['Source/MODEL'],
    'pdf': ['Source/PDF'],
    'gammaUPC': ['Source/PDF/gammaUPC'],
    'cernlib': ['Source/CERNLIB'],
    'generic': ['Source'],
    'running': ['Source/RUNNING'],
    'mc_born_support': ['Source/BornSupport/**'],
    'MadLoop': ['<pdir>/V*'],
    # C++ or external
    'fjcore': None, 'nlo_real_bridge': None, 'cts': None, 'iregi': None,
    'collier': None, 'ninja': None, 'avh_olo': None, 'tirust': None,
    'ninjars': None, 'LHAPDF': None, 'lhapdf': None, 'stdc++': None,
    'c++': None, 'dl': None, 'm': None, 'gfortran': None, 'quadmath': None,
    'pineappl_capi': None, 'fastjet': None, 'fastjettools': None,
    'fastjetplugins': None, 'siscone': None, 'siscone_spherical': None,
    'applgrid': None, 'APPLgrid': None, 'OLP': None,
}

#: Export lists of the shared libraries, the first that exists: an
#: executable sees only the names a shared library exports, and the
#: library's own calls resolve inside it.
LIBRARY_EXPORTS = {
    'mc_born_support': ('Source/BornSupport/exports.map',
                        'Source/BornSupport/exports.list'),
}

FORTRAN_SUFFIXES = {'.f': False, '.for': False, '.F': False,
                    '.f90': True, '.F90': True}


# --------------------------------------------------------------------------
# Reading Fortran
# --------------------------------------------------------------------------

_INCLUDE = re.compile(r"""^\s*include\s*['"]([^'"]+)['"]""", re.I)


def _strip(text, quote):
    """Blank string contents and drop a trailing comment. ``quote`` is the
    delimiter of a string left open by the previous line (free form)."""
    if not quote and "'" not in text and '"' not in text:
        position = text.find('!')
        return (text if position < 0 else text[:position]), None
    out = []
    i = 0
    length = len(text)
    while i < length:
        char = text[i]
        if quote:
            if char == quote:
                if i + 1 < length and text[i + 1] == quote:
                    i += 2
                    continue
                quote = None
                out.append(char)
            i += 1
            continue
        if char in '\'"':
            quote = char
            out.append(char)
        elif char == '!':
            break
        else:
            out.append(char)
        i += 1
    return ''.join(out), quote


def _resolve_include(name, directory, include_dirs):
    for base in (directory,) + tuple(include_dirs):
        path = os.path.join(base, name)
        if os.path.isfile(path):
            return path
    return None


_STATEMENT_CACHE = {}


def statements(path, free=None, include_dirs=(), _seen=None):
    """The statements of a Fortran file as (text, line): lower case, with
    comments removed, string contents blanked, continuation lines joined
    and INCLUDE lines replaced by the statements of the included file (at
    the line of the INCLUDE). An included file is looked up next to
    ``path`` (not next to the file a symbolic link points to), then in
    ``include_dirs``."""
    if free is None:
        free = FORTRAN_SUFFIXES.get(os.path.splitext(path)[1], False)
    seen = set() if _seen is None else _seen
    real = os.path.realpath(path)
    if real in seen:
        return []
    seen.add(real)
    directory = os.path.dirname(path)
    result = []
    for item in _file_statements(real, free):
        if isinstance(item[0], tuple):
            (name,), number = item
            target = _resolve_include(name, directory, include_dirs)
            if target:
                for text, _ in statements(target, free, include_dirs, seen):
                    result.append((text, number))
        else:
            result.append(item)
    seen.discard(real)
    return result


def _file_statements(real, free):
    """The statements of one physical file, cached, with each INCLUDE left
    as ((name,), line)."""
    try:
        stamp = os.stat(real)
        key = (real, free, stamp.st_mtime_ns, stamp.st_size)
    except OSError:
        return []
    if key in _STATEMENT_CACHE:
        return _STATEMENT_CACHE[key]
    with open(real, errors='replace') as stream:
        lines = stream.read().splitlines()
    result = []
    state = {'text': None, 'line': 0, 'open': False}

    def flush():
        if state['text'] is not None:
            for part in state['text'].split(';'):
                part = part.strip()
                if part:
                    result.append((part.lower(), state['line']))
        state['text'] = None
        state['open'] = False

    quote = None
    for number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        if free:
            body = raw
            if body.lstrip().startswith('#'):
                continue
            continued = state['text'] is not None and state['open']
        else:
            if raw[0] in 'cC*!dD#':
                continue
            if raw[0] == '\t':
                body = raw[1:]
                continued = body[:1] in '123456789'
                if continued:
                    body = body[1:]
            else:
                if '!' in raw[:5]:
                    continue
                continued = len(raw) > 5 and raw[5] not in ' 0'
                body = raw[6:]
        include = _INCLUDE.match(body)
        if include and not continued:
            flush()
            quote = None
            result.append(((include.group(1),), number))
            continue
        text, quote = _strip(body, quote if continued else None)
        if free:
            stripped = text.strip()
            if not stripped:
                continue
            if continued and stripped.startswith('&'):
                stripped = stripped[1:]
            is_open = stripped.endswith('&')
            if is_open:
                stripped = stripped[:-1]
            if continued:
                state['text'] += ' ' + stripped
            else:
                flush()
                state['text'] = stripped
                state['line'] = number
            state['open'] = is_open
            if not is_open:
                flush()
        else:
            if continued and state['text'] is not None:
                state['text'] += text
            else:
                flush()
                state['text'] = text
                state['line'] = number
    flush()
    _STATEMENT_CACHE[key] = result
    return result


# --------------------------------------------------------------------------
# Units and references
# --------------------------------------------------------------------------

# a parenthesised selector, one nested level deep: (kind(1d0)), (len=*)
_SELECTOR = r'\((?:[^()]|\([^()]*\))*\)'
_TYPE = (r'(?:(?:integer|real|logical|complex|character|double\s*precision|'
         r'double\s*complex)\b|type\s*%s|class\s*%s)'
         r'(?:\s*\*\s*(?:\d+|%s))?(?:\s*%s)?' % ((_SELECTOR,) * 4))
_PREFIX = r'(?:(?:recursive|pure|elemental|impure|non_recursive|module)\s+)*'
_HEADER = re.compile(r'^%s(?:%s\s*)?%s(subroutine|function)\s+([a-z_]\w*)'
                     r'\s*(?:\(([^)]*)\))?' % (_PREFIX, _TYPE, _PREFIX))
_PROGRAM = re.compile(r'^program\s+([a-z_]\w*)')
_MODULE = re.compile(r'^module\s+(?!procedure\b)([a-z_]\w*)\s*$')
_BLOCK_DATA = re.compile(r'^block\s*data\b\s*([a-z_]\w*)?')
_ENTRY = re.compile(r'^entry\s+([a-z_]\w*)\s*(?:\(([^)]*)\))?')
_END_UNIT = re.compile(r'^end\s*(?:(?:subroutine|function|program|module|'
                       r'submodule|block\s*data|procedure)\b.*)?$')
_INTERFACE = re.compile(r'^(?:abstract\s+)?interface\b')
_END_INTERFACE = re.compile(r'^end\s*interface\b')
_TYPE_DEF = re.compile(r'^type\s*(?:,[^:]*)?::|^type\s+(?!is\b)[a-z_]\w*\s*$')
_END_TYPE = re.compile(r'^end\s*type\b')
_CALL = re.compile(r'\bcall\s+([a-z_]\w*)\s*(%)?')
_FUNCTION_REF = re.compile(r'(?<![%\w])([a-z_]\w*)\s*\(')
_NAME = re.compile(r'(?<![%\w])([a-z_]\w*)(?!\s*\()')
_DECLARATION = re.compile(
    r'^(?:%s|dimension\b|common\b|external\b|parameter\b|data\b|save\b|'
    r'implicit\b|use\b|intrinsic\b|equivalence\b|format\b|namelist\b|'
    r'include\b|procedure\b|intent\b|optional\b|allocatable\b|target\b|'
    r'pointer\b|private\b|public\b|import\b)' % _TYPE)
_TYPE_DECLARATION = re.compile(r'^%s\s*(?:,(.*?)::|::)?\s*(.*)$' % _TYPE)
_USE = re.compile(r'^use\b\s*(?:,\s*\w+\s*::|::)?\s*([a-z_]\w*)')


def _top_level_split(text):
    parts, depth, current = [], 0, []
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        if char == ',' and depth == 0:
            parts.append(''.join(current))
            current = []
        else:
            current.append(char)
    parts.append(''.join(current))
    return [part.strip() for part in parts if part.strip()]


class Unit(object):
    """A subprogram, program, module or block data of one file."""

    def __init__(self, kind, name, path, line, dummies=()):
        self.kind = kind
        self.name = name
        self.path = path
        self.real = os.path.realpath(path)
        self.line = line
        self.dummies = set(dummies)
        self.declared = set()
        self.arrays = set()
        self.externals = set()
        self.calls = []        # (name, line): CALL statements
        self.functions = []    # (name, line): name( in an expression
        self.arguments = []    # (name, line): bare names inside parentheses
        self.uses = set()      # the modules it uses
        self.host = None       # the module of a module procedure
        self.host_unit = None  # and its Unit
        self.container = None  # the unit an internal procedure belongs to
        self.contained = {}    # {name: Unit} of its internal procedures

    def symbol(self):
        """The linker name gfortran gives the unit on Linux."""
        if self.host:
            return '__%s_MOD_%s' % (self.host, self.name)
        return self.name + '_'

    def __repr__(self):
        return '%s %s (%s:%d)' % (self.kind, self.name, self.path, self.line)


def _declare(unit, text):
    if text.startswith('use'):
        match = _USE.match(text)
        if match:
            unit.uses.add(match.group(1))
        return
    if text.startswith('external'):
        unit.externals.update(
            name.strip() for name in text[len('external'):].replace(
                '::', ' ').split(',') if name.strip())
        return
    if text.startswith('procedure'):
        names = text.split('::', 1)[-1]
        unit.externals.update(_top_level_split(names))
        return
    if text.startswith('common'):
        body = re.sub(r'/[^/]*/', ',', text[len('common'):])
        for item in _top_level_split(body):
            match = re.match(r'([a-z_]\w*)\s*(\()?', item)
            if match:
                unit.declared.add(match.group(1))
                if match.group(2):
                    unit.arrays.add(match.group(1))
        return
    if text.startswith('dimension'):
        for item in _top_level_split(text[len('dimension'):]):
            match = re.match(r'([a-z_]\w*)', item.lstrip(':'))
            if match:
                unit.declared.add(match.group(1))
                unit.arrays.add(match.group(1))
        return
    if text.startswith('parameter'):
        for item in _top_level_split(text[len('parameter'):].strip()[1:-1]):
            match = re.match(r'([a-z_]\w*)', item)
            if match:
                unit.declared.add(match.group(1))
        return
    match = _TYPE_DECLARATION.match(text)
    if not match:
        return
    attributes, names = match.group(1) or '', match.group(2)
    array = 'dimension' in attributes
    is_external = 'external' in attributes
    for item in _top_level_split(names):
        name = re.match(r'([a-z_]\w*)\s*(\()?', item)
        if not name:
            continue
        if is_external:
            unit.externals.add(name.group(1))
            continue
        unit.declared.add(name.group(1))
        if array or name.group(2):
            unit.arrays.add(name.group(1))


def parse_units(path, include_dirs=(), free=None):
    """The units of one Fortran file and the names of the routines it
    declares in INTERFACE blocks (implemented elsewhere, often in C)."""
    units = []
    interfaces = set()
    stack = []   # frames: Unit, 'interface', 'type', ('body', name)
    for text, line in statements(path, free, include_dirs):
        top = stack[-1] if stack else None
        if top == 'type':
            if _END_TYPE.match(text):
                stack.pop()
            continue
        if top == 'interface' or isinstance(top, tuple):
            if _END_INTERFACE.match(text) and top == 'interface':
                stack.pop()
                continue
            header = _HEADER.match(text)
            if header:
                interfaces.add(header.group(2))
                stack.append(('body', header.group(2)))
                continue
            if isinstance(top, tuple) and _END_UNIT.match(text):
                stack.pop()
            continue
        if _INTERFACE.match(text):
            stack.append('interface')
            continue
        if _TYPE_DEF.match(text):
            stack.append('type')
            continue
        header = _HEADER.match(text)
        if header:
            dummies = _top_level_split(header.group(3) or '')
            unit = Unit(header.group(1), header.group(2), path, line, dummies)
            enclosing = next((frame for frame in reversed(stack)
                              if isinstance(frame, Unit)), None)
            if enclosing is not None and enclosing.kind == 'module':
                unit.host = enclosing.name
                unit.host_unit = enclosing
            elif enclosing is not None:
                unit.host = enclosing.host
                unit.host_unit = enclosing.host_unit
                unit.container = enclosing
                enclosing.contained[unit.name] = unit
            units.append(unit)
            stack.append(unit)
            continue
        for pattern, kind in ((_PROGRAM, 'program'), (_MODULE, 'module'),
                              (_BLOCK_DATA, 'block data')):
            match = pattern.match(text)
            if match:
                unit = Unit(kind, match.group(1) or '_block_data', path, line)
                units.append(unit)
                stack.append(unit)
                break
        else:
            entry = _ENTRY.match(text)
            current = next((frame for frame in reversed(stack)
                            if isinstance(frame, Unit)), None)
            if entry and current is not None:
                alias = Unit('entry', entry.group(1), path, line,
                             _top_level_split(entry.group(2) or ''))
                alias.parent = current
                alias.host = current.host
                alias.host_unit = current.host_unit
                alias.container = current.container
                if current.container is not None:
                    current.container.contained[alias.name] = alias
                units.append(alias)
                continue
            if _END_UNIT.match(text):
                if stack and isinstance(stack[-1], Unit):
                    stack.pop()
                continue
            if current is None:
                continue
            if _DECLARATION.match(text) and not text.startswith('data'):
                _declare(current, text)
                continue
            for match in _CALL.finditer(text):
                if not match.group(2):
                    current.calls.append((match.group(1), line))
            body = _CALL.sub(' ', text)
            for match in _FUNCTION_REF.finditer(body):
                current.functions.append((match.group(1), line))
            depth = 0
            start = None
            for index, char in enumerate(text):
                if char == '(':
                    if depth == 0:
                        start = index + 1
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0 and start is not None:
                        for name in _NAME.finditer(text[start:index]):
                            current.arguments.append((name.group(1), line))
                        start = None
    return units, interfaces


# --------------------------------------------------------------------------
# Output tree
# --------------------------------------------------------------------------

def generic_path(relative):
    """A path with its P and MadLoop directory names replaced by ``P*`` and
    ``V*``, so that outputs of different processes compare."""
    parts = relative.split('/')
    if len(parts) >= 2 and parts[0] == 'SubProcesses' and \
            parts[1].startswith('P'):
        parts[1] = 'P*'
        if len(parts) >= 4 and parts[2].startswith('V'):
            parts[2] = 'V*'
    return '/'.join(parts)


def _match(parts, patterns):
    if not patterns:
        return not parts
    if patterns[0] == '**':
        return any(_match(parts[index:], patterns[1:])
                   for index in range(len(parts) + 1))
    return bool(parts) and fnmatch.fnmatchcase(parts[0], patterns[0]) and \
        _match(parts[1:], patterns[1:])


def classify(relative):
    """The kind of a file from its path relative to the output root."""
    parts = generic_path(relative).split('/')
    for pattern, kind in CLASSIFICATION:
        if _match(parts, pattern.split('/')):
            return kind
    return 'driver'


def export_patterns(path):
    """The symbol patterns that a GNU version script (its ``global:`` part)
    or a macOS exported-symbols list exports, spelled as on Linux."""
    with open(path) as stream:
        text = stream.read()
    if path.endswith('.map'):
        match = re.search(r'global\s*:(.*?)(?:local\s*:|\})', text, re.S)
        items = match.group(1).split(';') if match else []
        return [item.strip() for item in items if item.strip()]
    # Mach-O adds one leading underscore to every symbol
    return [line.strip()[1:] for line in text.splitlines()
            if line.strip() and not line.strip().startswith('#')]


def _fortran_files(directory, recursive=False):
    found = []
    if not os.path.isdir(directory):
        return found
    for root, dirs, names in os.walk(directory):
        dirs.sort()
        for name in sorted(names):
            if os.path.splitext(name)[1] in FORTRAN_SUFFIXES:
                found.append(os.path.join(root, name))
        if not recursive:
            break
    return found


def _p_directories(output):
    base = os.path.join(output, 'SubProcesses')
    return sorted(name for name in os.listdir(base)
                  if name.startswith('P') and
                  os.path.isdir(os.path.join(base, name)) and
                  os.path.isfile(os.path.join(base, name, 'fks_info.inc')))


def _v_directories(pdir):
    return sorted(os.path.join(pdir, name) for name in os.listdir(pdir)
                  if name.startswith('V') and
                  os.path.isdir(os.path.join(pdir, name)))


_LINK_RECIPE = re.compile(r'-o\s+(\S+)')

#: The analysis that launch writes into SubProcesses/analyse_opts before it
#: compiles event generation (amcatnlo_run_interface.compile). The P
#: directory makefile includes that file, which output does not write.
DUMMY_ANALYSE_OPTS = ('FO_ANALYSE=analysis_dummy.o dbook.o '
                      'open_output_files_dummy.o HwU_dummy.o\n')


def _link_recipes(makefile):
    """{executable: link recipe}: for each rule with a plain target name,
    the first of its recipe lines that runs the Fortran compiler with
    ``-o`` and the target's own name, continuation lines joined."""
    with open(makefile) as stream:
        lines = stream.read().splitlines()
    result = {}
    for index, line in enumerate(lines):
        rule = re.match(r'^([A-Za-z_][\w.]*)\s*:(?!=)', line)
        if not rule:
            continue
        target = rule.group(1)
        position = index + 1
        while position < len(lines):
            recipe = lines[position]
            if not recipe.startswith('\t'):
                break
            while recipe.endswith('\\') and position + 1 < len(lines):
                position += 1
                recipe = recipe[:-1] + ' ' + lines[position].strip()
            output = _LINK_RECIPE.search(recipe)
            if output and output.group(1) == target and (
                    '$(FC)' in recipe or 'gfortran' in recipe):
                result[target] = recipe.strip()
                break
            position += 1
    return result


def launch_make_variables(output):
    """The make variables of launch that change a link line
    (amcatnlo_run_interface.compile writes them into make_opts): madloop
    when the output has MadLoop virtuals."""
    subprocesses = os.path.join(output, 'SubProcesses')
    if os.path.exists(os.path.join(output, 'OLP_virtuals')):
        return []
    for pdir in _p_directories(output):
        for vdir in _v_directories(os.path.join(subprocesses, pdir)):
            if os.path.isfile(os.path.join(vdir, 'loop_matrix.f')):
                return ['madloop=true']
    return []


def make_link_lines(pdir, make=None, variables=()):
    """({executable: [link items]}, error) of a P directory: the words of
    each link recipe as GNU make expands it (``variables``: extra NAME=VALUE
    assignments of the command line). The link lines are None when make is
    unavailable or fails, and error says why."""
    makefile = os.path.join(pdir, 'makefile')
    make = make or shutil.which('make')
    if not make:
        return None, 'no make program'
    if not os.path.isfile(makefile):
        return None, 'no makefile'
    recipes = _link_recipes(makefile)
    if not recipes:
        return None, 'no link recipe in the makefile'
    with tempfile.TemporaryDirectory() as scratch:
        # read after the makefile, which stays first in MAKEFILE_LIST (it
        # locates the P directory from there)
        wrapper = os.path.join(scratch, 'print.mk')
        with open(wrapper, 'w') as stream:
            stream.write('.PHONY: fortran_me_inventory_print\n')
            stream.write('fortran_me_inventory_print:\n')
            for target, recipe in sorted(recipes.items()):
                stream.write('\t$(info FORTRAN_ME_INVENTORY %s=%s)\n' %
                             (target, recipe.replace('$@', target)))
            stream.write('\t@:\n')
        command = [make, '-s', '-f', 'makefile', '-f', wrapper]
        if not os.path.isfile(os.path.join(os.path.dirname(pdir),
                                           'analyse_opts')):
            # make looks for an include it does not find in the -I
            # directories, so ../analyse_opts resolves to the scratch copy
            # and the output is left as it is.
            search = os.path.join(scratch, 'search')
            os.mkdir(search)
            with open(os.path.join(scratch, 'analyse_opts'), 'w') as stream:
                stream.write(DUMMY_ANALYSE_OPTS)
            command += ['-I', search]
        command.extend(variables)
        command.append('fortran_me_inventory_print')
        try:
            process = subprocess.run(
                command, cwd=pdir, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, universal_newlines=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as error:
            return None, str(error)
    if process.returncode != 0:
        errors = process.stderr.strip().splitlines()
        return None, errors[-1] if errors else 'make failed'
    values = {}
    for line in process.stdout.splitlines():
        if line.startswith('FORTRAN_ME_INVENTORY '):
            name, _, value = line[len('FORTRAN_ME_INVENTORY '):].partition('=')
            values[name] = value.split()
    return dict((target, values.get(target, []))
                for target in recipes), None


def _library_name(item):
    if item.startswith('-l'):
        return item[2:]
    base = os.path.basename(item)
    match = re.match(r'lib(.+?)\.(?:a|so|dylib)$', base)
    return match.group(1) if match else None


class Inventory(object):
    """The Fortran units of one output and their link domains."""

    def __init__(self, output, make=None):
        self.output = os.path.abspath(output)
        self.make = make
        self._parsed = {}
        self._exports = {}
        self.unknown_libraries = set()
        self.unresolved_objects = set()
        self.pdirs = _p_directories(self.output)
        self.link_lines = {}
        self.link_errors = {}
        variables = launch_make_variables(self.output)
        for pdir in self.pdirs:
            lines, error = make_link_lines(
                os.path.join(self.output, 'SubProcesses', pdir), make,
                variables)
            self.link_lines[pdir] = lines
            if error:
                self.link_errors[pdir] = error

    def relative(self, path):
        return os.path.relpath(path, self.output)

    def parse(self, path):
        """The units of a file. A template that several P directories link
        to is parsed once: only its declarations could differ, through the
        files it includes, and the call graph does not depend on them."""
        key = os.path.realpath(path)
        if key not in self._parsed:
            include_dirs = (os.path.join(self.output, 'lib'),
                            os.path.join(self.output, 'Source'))
            try:
                self._parsed[key] = parse_units(path, include_dirs)
            except (OSError, UnicodeError):
                self._parsed[key] = ([], set())
        return self._parsed[key]

    def holds_program(self, path):
        return any(unit.kind == 'program' for unit in self.parse(path)[0])

    def library_files(self, pdir, name):
        """The Fortran files of a library: those of its source directories
        but the files of a PROGRAM (MadLoop's check_sa.f, for one), which
        no library holds."""
        directories = LIBRARY_SOURCES.get(name, False)
        if directories is False:
            self.unknown_libraries.add(name)
            return []
        files = []
        for directory in directories or ():
            if directory == '<pdir>/V*':
                for vdir in _v_directories(pdir):
                    files.extend(_fortran_files(vdir))
            elif directory.endswith('/**'):
                files.extend(_fortran_files(
                    os.path.join(self.output, directory[:-3]), True))
            else:
                files.extend(_fortran_files(
                    os.path.join(self.output, directory)))
        return [path for path in files if not self.holds_program(path)]

    def exports(self, name):
        """The symbol patterns a shared library exports, None without an
        export list."""
        if name not in self._exports:
            self._exports[name] = None
            for relative in LIBRARY_EXPORTS.get(name, ()):
                path = os.path.join(self.output, relative)
                if os.path.isfile(path):
                    self._exports[name] = export_patterns(path)
                    break
        return self._exports[name]

    def exported(self, scope, unit):
        return any(fnmatch.fnmatchcase(unit.symbol(), pattern)
                   for pattern in self.exports(scope))

    #: Where the P directory makefile finds the source of an object.
    OBJECT_DIRECTORIES = ('.', '../../FixedOrderAnalysis')

    def object_source(self, pdir, item):
        """The source of an object of a link line: a Fortran path, '' for
        C or C++ code, None when not found."""
        stem = os.path.splitext(item)[0]
        for directory in self.OBJECT_DIRECTORIES:
            base = os.path.normpath(os.path.join(pdir, directory, stem))
            for suffix in FORTRAN_SUFFIXES:
                if os.path.isfile(base + suffix):
                    return base + suffix
            for suffix in ('.c', '.cc', '.cpp', '.cxx'):
                if os.path.isfile(base + suffix):
                    return ''
        return None

    def domain(self, pdir_name, executable=None):
        """[(path, rank, scope)] of the Fortran files an executable of a P
        directory links, in link order: rank 0 for its objects, then one
        rank per library. The scope is the name of a shared library with an
        export list, None otherwise. Without a link line: every file of the
        P directory, its MadLoop and the libraries, all of rank 0 and scope
        None."""
        pdir = os.path.join(self.output, 'SubProcesses', pdir_name)
        lines = self.link_lines.get(pdir_name)
        if executable is None or not lines or executable not in lines:
            files = [path for path in _fortran_files(pdir)
                     if not self.holds_program(path) or
                     os.path.basename(path) in PROGRAM_FILES]
            files.extend(self.library_files(pdir, 'MadLoop'))
            for name in ('dhelas', 'model', 'pdf', 'gammaUPC', 'cernlib',
                         'generic', 'running', 'mc_born_support'):
                files.extend(self.library_files(pdir, name))
            return [(path, 0, None) for path in files]
        files = []
        libraries = []
        for item in lines[executable]:
            if item.endswith('.o'):
                path = self.object_source(pdir, item)
                if path:
                    files.append((path, 0, None))
                elif path is None:
                    self.unresolved_objects.add(item)
                continue
            name = _library_name(item)
            if name and name not in libraries:
                libraries.append(name)
        for rank, name in enumerate(libraries, 1):
            scope = name if self.exports(name) is not None else None
            files.extend((path, rank, scope)
                         for path in self.library_files(pdir, name))
        return files

    def executables(self, pdir_name):
        lines = self.link_lines.get(pdir_name)
        if lines:
            return sorted(lines)
        pdir = os.path.join(self.output, 'SubProcesses', pdir_name)
        return sorted(PROGRAM_FILES[name] for name in PROGRAM_FILES
                      if os.path.isfile(os.path.join(pdir, name)))

    def program_file(self, pdir_name, executable):
        pdir = os.path.join(self.output, 'SubProcesses', pdir_name)
        for name, target in PROGRAM_FILES.items():
            if target == executable and \
                    os.path.isfile(os.path.join(pdir, name)):
                return os.path.join(pdir, name)
        return None

    def graph(self, files):
        """(scopes, units, scope_of) of [(path, rank, scope)]: {scope:
        (definitions, functions)} with definitions {name: [Unit]} and the
        names some file defines as a function, every unit of the files, and
        {real path: scope} of the files of the shared libraries.

        In the executable (scope None) a name resolves as the linker does:
        to the definitions of the lowest rank (the objects, then the first
        library that has it), and to a shared library only if it exports
        the name. In a shared library, a name resolves inside it."""
        ranked = collections.defaultdict(list)
        private = collections.defaultdict(lambda: collections.defaultdict(list))
        units = []
        scope_of = {}
        self.modules = {}
        for path, rank, scope in files:
            file_units, _ = self.parse(path)
            if scope is not None:
                scope_of[os.path.realpath(path)] = scope
            for unit in file_units:
                units.append(unit)
                if unit.kind == 'module':
                    self.modules.setdefault(unit.name, unit)
                # programs are roots, internal procedures are local names
                if unit.kind == 'program' or unit.container is not None:
                    continue
                if scope is None:
                    ranked[unit.name].append((rank, unit))
                    continue
                private[scope][unit.name].append(unit)
                if self.exported(scope, unit):
                    ranked[unit.name].append((rank, unit))
        definitions = {}
        for name, candidates in ranked.items():
            first = min(rank for rank, _ in candidates)
            definitions[name] = [unit for rank, unit in candidates
                                 if rank == first]
        scopes = {None: definitions}
        scopes.update(private)

        def functions(table):
            return set(name for name, defined in table.items()
                       if any(u.kind in ('function', 'entry')
                              for u in defined))
        return (dict((scope, (table, functions(table)))
                     for scope, table in scopes.items()),
                units, scope_of)

    def visible(self, unit):
        """(declared, arrays): the data names a unit sees: its own, those
        of the units that contain it, of its module and of the modules
        they use."""
        frames = []
        frame = unit
        while frame is not None:
            frames.append(frame)
            frame = frame.container
        if unit.host_unit is not None:
            frames.append(unit.host_unit)
        for name in set(name for frame in list(frames)
                        for name in frame.uses):
            if name in self.modules:
                frames.append(self.modules[name])
        declared, arrays = set(), set()
        for frame in frames:
            declared |= frame.declared
            arrays |= frame.arrays
        return declared, arrays

    def callees(self, unit, definitions, functions):
        """(name, line, how, [callee Unit]) of the routines a unit names:
        its own internal procedures and those of its containers first,
        then the definitions of its scope. A name followed by ( is a
        function unless it is an array the unit sees; a bare name in
        parentheses is a routine passed as an argument when it is EXTERNAL
        or not a declared variable."""
        local = {}
        frame = unit
        while frame is not None:
            for name, inner in frame.contained.items():
                local.setdefault(name, inner)
            frame = frame.container
        declared, arrays = self.visible(unit)

        def targets(name):
            if name in local:
                return [local[name]]
            return definitions.get(name, [])
        found = []
        for name, line in unit.calls:
            hits = targets(name)
            if hits:
                found.append((name, line, 'call', hits))
        for name, line in unit.functions:
            if name in arrays or name == unit.name or name in unit.dummies:
                continue
            if (local[name].kind in ('function', 'entry') if name in local
                    else name in functions):
                found.append((name, line, 'function', targets(name)))
        for name, line in unit.arguments:
            if name == unit.name or name in unit.dummies:
                continue
            hits = targets(name)
            if hits and (name in unit.externals or name not in declared):
                found.append((name, line, 'argument', hits))
        return found

    def reach(self, pdir_name, executable):
        """Edges reached from an executable's PROGRAM, breadth first:
        [(caller Unit, name, line, how, callee Unit, chain)], where chain is
        the shortest list of routine names from the PROGRAM to the caller,
        and {real path: path in this P directory} of the files linked."""
        files = self.domain(pdir_name, executable)
        program = self.program_file(pdir_name, executable)
        if program and program not in [path for path, _, _ in files]:
            files.append((program, 0, None))
        local = dict((os.path.realpath(path), path) for path, _, _ in files)
        scopes, units, scope_of = self.graph(files)
        program_real = os.path.realpath(program) if program else None
        roots = [unit for unit in units if unit.kind == 'program' and
                 (program is None or unit.real == program_real)]
        edges = []
        chains = dict((id(unit), (unit.name,)) for unit in roots)
        queue = collections.deque(roots)
        done = set()
        while queue:
            unit = queue.popleft()
            if id(unit) in done:
                continue
            done.add(id(unit))
            chain = chains[id(unit)]
            targets = []
            if unit.kind == 'entry':
                targets.append(unit.parent)
            definitions, functions = scopes[scope_of.get(unit.real)]
            for name, line, how, hits in self.callees(unit, definitions,
                                                      functions):
                for callee in hits:
                    edges.append((unit, name, line, how, callee, chain))
                    targets.append(callee)
            for callee in targets:
                if id(callee) not in chains:
                    chains[id(callee)] = chain + (callee.name,)
                    queue.append(callee)
        return edges, local


def inventory(output, make=None):
    """The G7 inventory of an NLO output as a dict:

    ``files``: {relative path: kind} of every Fortran file of a reported
    kind (P directories, MadLoop, Source);
    ``entries``: one record per call edge from driver code into a reported
    kind: P directory, executable, caller (file and routine), callee (file,
    routine and kind), line, how it is named, whether the kind is
    matrix-element code (``gated``) and the shortest chain of routines
    from the PROGRAM;
    ``reached``: {kind: sorted relative paths} of the files of a reported
    kind that some run executable reaches;
    ``link_lines``: {P directory: None, or why make gave no link line};
    ``unknown_libraries`` and ``unresolved_objects`` of the link lines.
    """
    inv = Inventory(output, make)
    files = {}
    for path in _fortran_files(os.path.join(inv.output, 'Source'), True):
        kind = classify(inv.relative(path))
        if kind in REPORTED_KINDS:
            files[inv.relative(path)] = kind
    entries = []
    reached = collections.defaultdict(set)
    for pdir_name in inv.pdirs:
        pdir = os.path.join(inv.output, 'SubProcesses', pdir_name)
        paths = _fortran_files(pdir)
        for vdir in _v_directories(pdir):
            paths.extend(_fortran_files(vdir))
        for path in paths:
            kind = classify(inv.relative(path))
            if kind in REPORTED_KINDS:
                files[inv.relative(path)] = kind
        for executable in inv.executables(pdir_name):
            seen = set()
            edges, local = inv.reach(pdir_name, executable)
            for caller, name, line, how, callee, chain in edges:
                callee_file = inv.relative(local.get(callee.real,
                                                     callee.path))
                callee_kind = classify(callee_file)
                if callee_kind not in REPORTED_KINDS:
                    continue
                if executable in RUN_EXECUTABLES:
                    reached[callee_kind].add(callee_file)
                caller_file = inv.relative(local.get(caller.real,
                                                     caller.path))
                caller_kind = classify(caller_file)
                # Edges inside matrix-element code, or inside one support
                # library, are not entries.
                if caller_kind in ME_KINDS or caller_kind == callee_kind:
                    continue
                key = (caller_file, caller.name, name, callee_file)
                if key in seen:
                    continue
                seen.add(key)
                entries.append({
                    'pdir': pdir_name,
                    'executable': executable,
                    'run': executable in RUN_EXECUTABLES,
                    'caller_file': caller_file,
                    'caller': caller.name,
                    'line': line,
                    'how': how,
                    'callee': name,
                    'callee_file': callee_file,
                    'kind': callee_kind,
                    'gated': callee_kind in ME_KINDS,
                    'chain': list(chain),
                })
    return {
        'output': inv.output,
        'files': files,
        'entries': entries,
        'reached': dict((kind, sorted(paths))
                        for kind, paths in reached.items()),
        'link_lines': dict((pdir, inv.link_errors.get(pdir))
                           for pdir in inv.pdirs),
        'unknown_libraries': sorted(inv.unknown_libraries),
        'unresolved_objects': sorted(inv.unresolved_objects),
    }


def entry_signature(entry):
    """(caller routine, generic caller file, callee kind) of an entry: the
    unit of the G7 allow-list."""
    return (entry['caller'], generic_path(entry['caller_file']),
            entry['kind'])


def gated_signatures(result, run_only=True):
    """{signature: sorted executables} of the entries into matrix-element
    code (of the run executables only, by default)."""
    found = collections.defaultdict(set)
    for entry in result['entries']:
        if entry['gated'] and (entry['run'] or not run_only):
            found[entry_signature(entry)].add(entry['executable'])
    return dict((key, sorted(value)) for key, value in found.items())


def _entry_lines(entries):
    grouped = collections.defaultdict(set)
    chains = {}
    for entry in entries:
        key = (entry['kind'], entry['caller'],
               generic_path(entry['caller_file']),
               re.sub(r'\d+', 'N', entry['callee']))
        grouped[key].add(entry['executable'])
        chain = entry['chain'] + [entry['callee']]
        if key not in chains or len(chain) < len(chains[key]):
            chains[key] = chain
    lines = []
    for key in sorted(grouped):
        kind, caller, path, callee = key
        lines.append('  [%s] %s (%s) -> %s: %s' % (
            kind, caller, path, callee, ', '.join(sorted(grouped[key]))))
        lines.append('      e.g. %s' % ' > '.join(chains[key]))
    return lines


def summary(result):
    """A text report of an inventory."""
    lines = ['Fortran matrix-element inventory of %s' % result['output']]
    by_kind = collections.Counter(result['files'].values())
    lines.append('')
    lines.append('Files by kind (P directories, MadLoop and Source):')
    for kind in REPORTED_KINDS:
        if by_kind.get(kind):
            lines.append('  %-16s %5d%s' % (
                kind, by_kind[kind],
                '' if kind in ME_KINDS else '   (not matrix elements)'))
    run = [entry for entry in result['entries'] if entry['run']]
    lines.append('')
    lines.append('Run-time entries into matrix-element code '
                 '(caller -> callee [kind]: executables):')
    lines.extend(_entry_lines([e for e in run if e['gated']]) or
                 ['  none'])
    lines.append('')
    lines.append('Run-time entries into the support libraries:')
    lines.extend(_entry_lines([e for e in run if not e['gated']]) or
                 ['  none'])
    other = [entry for entry in result['entries']
             if not entry['run'] and entry['gated']]
    if other:
        lines.append('')
        lines.append('Entries of the other executables (checks, standalone '
                     'tools):')
        lines.extend(_entry_lines(other))
    missing = dict((pdir, error)
                   for pdir, error in result['link_lines'].items() if error)
    if missing:
        lines.append('')
        lines.append('No link line from make (every file of the P '
                     'directory followed):')
        for pdir in sorted(missing):
            lines.append('  %s: %s' % (pdir, missing[pdir]))
    if result['unknown_libraries']:
        lines.append('Unknown libraries: %s' %
                     ', '.join(result['unknown_libraries']))
    if result['unresolved_objects']:
        lines.append('Objects without a source: %s' %
                     ', '.join(result['unresolved_objects']))
    return '\n'.join(lines)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('output', help='an NLO output directory')
    parser.add_argument('--json', action='store_true',
                        help='print the whole inventory as JSON')
    parser.add_argument('--edges', action='store_true',
                        help='list every entry edge, per P directory')
    args = parser.parse_args(argv)
    result = inventory(args.output)
    if args.json:
        json.dump(result, sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write('\n')
        return 0
    print(summary(result))
    if args.edges:
        for entry in result['entries']:
            print('%(pdir)s %(executable)s: %(caller_file)s:%(line)d '
                  '%(caller)s -> %(callee)s (%(callee_file)s) [%(kind)s, '
                  '%(how)s]' % entry)
            print('    ' + ' > '.join(entry['chain'] + [entry['callee']]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
