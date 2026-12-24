"""DeltaR mode 3 (IDE 18) mint_grids marker: Python mirror and Fortran harness.

The row is written by write_grids_to_file for deltar_mode=3 stage-1 grids
(imode>=1, not fixed order) and checked by read_grids_from_file at imode=2:

    IDE 18 version qcut(2) ratio(2) density(2) running virtual_in_s
           explicit_sum kl_sum copies fold_xi fold_y fold_phi
           kernel sudakov_remnant run_hard
           screen pt0(2) project dipoles pdf ordering
           shared(2) ordered fsr_ptmin(2) isr_cover isr_restore hf_guard born_scales
           evolution isr_shape lattice label_average isr_control

This is version 11. Version 1 rows (written before deltar_kernel,
deltar_sudakov_remnant and deltar_run_hard existed) stop at fold_phi,
version 2 rows (written before deltar_screen, deltar_pt0, deltar_project,
deltar_dipoles, deltar_pdf and deltar_ordering existed) stop at run_hard, and
version 3 rows (written before deltar_shared, deltar_ordered and
deltar_fsr_ptmin existed) stop at ordering. Version 4 stops at fsr_ptmin.
Version 5 stops at isr_cover. Version 6 ends at born_scales. Version 7 ends
at evolution and implies isr_shape=0. Version 8 ends at isr_shape and implies
lattice=0 (the Cartesian radiation folds; lattice=1 requires one of LATTICE_RULES).
Version 9 ends at lattice and implies label_average=0 (the drawn assignment
of the pooled sites to the two lists; label_average=1 needs screen=1,
sudakov_remnant=1 and ordered=0, and allows any folds, lattice, shared and
isr_restore).
Version 10 ends at label_average, implies isr_control=0 and requires
kl_sum=0. Version 11 adds deltar_isr_control (0 to 3, an integration
variance control with unchanged mean; nonzero needs kernel=2, shared=0,
isr_cover=1 and isr_shape=2, hence isr_restore) and accepts kl_sum (word 11,
MCExplicitKLSum) 0 or 1, compared like any other word at generation and by
the split-grid combiner.
The Fortran reader refuses all ten, so such grids never generate with a newer build, but read_marker,
decode and problem still accept them for offline analysis of historical runs
(signs.py); problem(values, current=True) mirrors the Fortran reader of this
build instead. implied() gives the settings an older row stands for, with
known later switches set to their original off values. Each version appends to the previous
layout, so a field keeps its position in every version that has it.

Doubles are stored as the two little-endian 32-bit words of Fortran
transfer(x, int32(2)), so the split-grid combiner, which turns IDE fields into
Python floats and back with int(round(.)), keeps every bit.

build_harness() compiles the real grid procedures, extracted from
Template/NLO/SubProcesses/mint_module.f90, into a stub module with a tiny
driver. The tests use it to write grids, combine them and read them back
exactly as madevent_mintMC would.
"""
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

TAG = 'IDE 18'
VERSION = 11
# The same row in a grid of the summed hard remainder, see test_grid22.py.
HARD_VERSION = 12
# Row length (integers after the tag) of every schema version so far.
LENGTHS = {1: 15, 2: 18, 3: 25, 4: 30, 5: 31, 6: 34, 7: 35, 8: 36, 9: 37, 10: 38, 11: 39}
LENGTH = LENGTHS[VERSION]
FIELDS = ('version', 'qcut', 'ratio', 'density', 'running', 'virtual_in_s',
          'explicit_sum', 'kl_sum', 'copies', 'fold_xi', 'fold_y', 'fold_phi',
          'kernel', 'sudakov_remnant', 'run_hard',
          'screen', 'pt0', 'project', 'dipoles', 'pdf', 'ordering',
          'shared', 'ordered', 'fsr_ptmin', 'isr_cover',
          'isr_restore', 'hf_guard', 'born_scales', 'evolution', 'isr_shape', 'lattice',
          'label_average', 'isr_control')
# Fields of each version (version 1 stops at fold_phi, version 2 at
# run_hard, version 3 at ordering, version 4 at fsr_ptmin).
VERSION_FIELDS = {1: FIELDS[:12], 2: FIELDS[:15], 3: FIELDS[:21], 4: FIELDS[:24],
                  5: FIELDS[:25], 6: FIELDS[:28], 7: FIELDS[:29], 8: FIELDS[:30],
                  9: FIELDS[:31], 10: FIELDS[:32], 11: FIELDS}
# Index of each field in the row (0-based; Fortran values(k) is k-1 here).
# A double takes the two words at its index and the next one.
POSITIONS = {'version': 0, 'qcut': 1, 'ratio': 3, 'density': 5, 'running': 7,
             'virtual_in_s': 8, 'explicit_sum': 9, 'kl_sum': 10, 'copies': 11,
             'fold_xi': 12, 'fold_y': 13, 'fold_phi': 14, 'kernel': 15,
             'sudakov_remnant': 16, 'run_hard': 17, 'screen': 18, 'pt0': 19,
             'project': 21, 'dipoles': 22, 'pdf': 23, 'ordering': 24, 'shared': 25,
             'ordered': 27, 'fsr_ptmin': 28, 'isr_cover': 30,
             'isr_restore': 31, 'hf_guard': 32, 'born_scales': 33, 'evolution': 34,
             'isr_shape': 35, 'lattice': 36, 'label_average': 37, 'isr_control': 38}
DOUBLES = ('qcut', 'ratio', 'density', 'pt0', 'shared', 'fsr_ptmin')
LOGICALS = ('running', 'virtual_in_s', 'explicit_sum', 'kl_sum', 'sudakov_remnant', 'run_hard',
            'project', 'dipoles', 'pdf', 'ordered', 'isr_cover',
            'isr_restore', 'hf_guard', 'born_scales', 'lattice', 'label_average')
KERNELS = (0, 1, 2)
SCREENS = (0, 1, 2)
ORDERINGS = (0, 1, 2)
# Allowed values of the integer choices.
CHOICES = {'kernel': KERNELS, 'screen': SCREENS, 'ordering': ORDERINGS,
           'evolution': (0, 1, 2, 3), 'isr_shape': (0, 1, 2),
           'isr_control': (0, 1, 2, 3)}
# Word 34 is evolution + 4*shower_pdf. A build without deltar_shower_pdf
# refuses a grid that has it on.
SHOWER_PDFS = (0, 1, 2)
# Settings each version adds to the previous one.
ADDED = {2: ('kernel', 'sudakov_remnant', 'run_hard'),
         3: ('screen', 'pt0', 'project', 'dipoles', 'pdf', 'ordering'),
         4: ('shared', 'ordered', 'fsr_ptmin'),
         5: ('isr_cover',), 6: ('isr_restore', 'hf_guard', 'born_scales'),
         7: ('evolution',), 8: ('isr_shape',), 9: ('lattice',),
         10: ('label_average',), 11: ('isr_control',)}
# Settings mode 3 requires; anything else is an invalid row. Version 11
# allows either kl_sum (MCExplicitKLSum); earlier versions require it off.
REQUIRED = {'virtual_in_s': True, 'explicit_sum': True, 'kl_sum': False, 'copies': 1}
FREE_KL_SUM = 11
# What a nonzero isr_control (version 11) needs.
CONTROL_NEEDS = {'kernel': 2, 'shared': 0.0, 'isr_cover': True, 'isr_shape': 2}
CONTROL_RULE = 'isr_control requires kernel=2, shared=0, isr_cover, isr_shape=2'
# The only folds (xi, y, phi) of the radiation lattice (version 9).
# label_average (version 10) needs screen=1, sudakov_remnant and not ordered
# and allows any folds.
LATTICE_FOLDS = (4, 4, 2)
LATTICE_RULES = (LATTICE_FOLDS, (4, 4, 4), (8, 4, 4), (8, 8, 4))

# Stop messages of mint_module.f90 (substrings).
MISSING = 'DeltaR mode 3 marker (IDE 18) missing from mint_grids'
UNEXPECTED = 'DeltaR mode 3 (IDE 18) grids used without deltar_mode=3'
DIFFERENT = 'DeltaR mode 3 settings differ from mint_grids'
MALFORMED = 'Malformed DeltaR mode 3 (IDE 18) row'
DUPLICATE = 'more than one DeltaR mode 3 (IDE 18) row'
VERSIONED = 'mint_grids was written by another version of the code'
OLD_VERSIONED = 'Unsupported DeltaR mode 3 (IDE 18) schema version'      # older readers
INVALID = 'Invalid DeltaR mode 3 (IDE 18) row'
SETTINGS_INVALID = 'Invalid DeltaR mode 3 settings for the IDE 18 grid marker'
MESSAGES = (MISSING, UNEXPECTED, DIFFERENT, MALFORMED, DUPLICATE, VERSIONED,
            OLD_VERSIONED, INVALID, SETTINGS_INVALID)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MINT = ROOT / 'Template/NLO/SubProcesses/mint_module.f90'
RUN_INC = ROOT / 'Template/NLO/Source/run.inc'

# run.inc commons each mode 3 input is read from (all in c_deltar_<name>).
INPUTS = ('deltar_mode', 'deltar_qcut', 'deltar_ratio', 'deltar_density', 'deltar_running',
          'deltar_kernel', 'deltar_sudakov_remnant', 'deltar_run_hard',
          'deltar_screen', 'deltar_pt0', 'deltar_project', 'deltar_dipoles', 'deltar_pdf',
          'deltar_ordering', 'deltar_shared', 'deltar_ordered', 'deltar_fsr_ptmin',
          'deltar_isr_cover', 'deltar_isr_restore', 'deltar_hf_guard', 'deltar_born_scales',
          'deltar_evolution', 'deltar_shower_pdf', 'deltar_isr_shape', 'deltar_lattice',
          'deltar_label_average', 'deltar_isr_control')

# The settings of versions 2 to 11 (kernel to isr_control) at their run card
# defaults; those of version 4 are off, which is what a version 3 row means.
SETTINGS = {'qcut': 1.0, 'ratio': 1.5, 'density': 1.0, 'running': True,
            'virtual_in_s': True, 'explicit_sum': True, 'kl_sum': False, 'copies': 1,
            'folds': (1, 1, 1), 'kernel': 1, 'sudakov_remnant': True, 'run_hard': False,
            'screen': 1, 'pt0': 0.0, 'project': False, 'dipoles': True, 'pdf': True,
            'ordering': 0, 'shared': 0.0, 'ordered': False, 'fsr_ptmin': 0.0,
            'isr_cover': False, 'isr_restore': False, 'hf_guard': False, 'born_scales': False,
            'evolution': 0, 'shower_pdf': 0, 'isr_shape': 0, 'lattice': False, 'label_average': False,
            'isr_control': 0}
# Settings the run card sets (the others come from FKS_params.dat and the
# channel's folds).
CARD = ('qcut', 'ratio', 'density', 'running', *ADDED[2], *ADDED[3], *ADDED[4],
        *ADDED[5], *ADDED[6], *ADDED[7], 'shower_pdf', *ADDED[8], *ADDED[9], *ADDED[10], *ADDED[11])


def words(x):
    """Fortran transfer(double, int32(2)) on a little-endian machine."""
    return list(struct.unpack('<ii', struct.pack('<d', x)))


def double(lo, hi):
    return struct.unpack('<d', struct.pack('<ii', lo, hi))[0]


def encode(s, version=VERSION):
    """IDE 18 fields of settings s (with the writer's +0 canonicalization).
    An earlier version gives the row that build wrote for the same settings."""
    if version not in LENGTHS:
        raise ValueError(f'unknown {TAG} version {version}')
    s = {**SETTINGS, **s}
    plus = lambda x: 0.0 if x == 0 else x
    row = [version]
    for name in ('qcut', 'ratio', 'density'):
        row += words(plus(s[name]))
    row += [int(s['running']), int(s['virtual_in_s']), int(s['explicit_sum']),
            int(s['kl_sum']), s['copies']]
    row += list(s['folds'])
    if version >= 2:
        row += [s['kernel'], int(s['sudakov_remnant']), int(s['run_hard'])]
    if version >= 3:
        row += [s['screen'], *words(plus(s['pt0'])), int(s['project']), int(s['dipoles']),
                int(s['pdf']), s['ordering']]
    if version >= 4:
        row += [*words(plus(s['shared'])), int(s['ordered']), *words(plus(s['fsr_ptmin']))]
    if version >= 5:
        row.append(int(s['isr_cover']))
    if version >= 6:
        row.extend(int(s[name]) for name in ADDED[6])
    if version >= 7:
        row.append(s['evolution'] + 4*s['shower_pdf'])
    if version >= 8:
        row.append(s['isr_shape'])
    if version >= 9:
        row.append(int(s['lattice']))
    if version >= 10:
        row.append(int(s['label_average']))
    if version >= 11:
        row.append(s['isr_control'])
    assert len(row) == LENGTHS[version]
    return row


def decode(values):
    """Settings of a row of any known version (only the fields it stores)."""
    if not values or values[0] not in LENGTHS:
        raise ValueError(f'{TAG} has unknown version {values[0] if values else None}')
    if len(values) != LENGTHS[values[0]]:
        raise ValueError(f'{TAG} version {values[0]} needs {LENGTHS[values[0]]} integers, '
                         f'found {len(values)}')
    v = values
    s = {'version': v[0], 'qcut': double(*v[1:3]), 'ratio': double(*v[3:5]),
         'density': double(*v[5:7]), 'running': bool(v[7]), 'virtual_in_s': bool(v[8]),
         'explicit_sum': bool(v[9]), 'kl_sum': bool(v[10]), 'copies': v[11],
         'folds': tuple(v[12:15])}
    if v[0] >= 2:
        s.update(kernel=v[15], sudakov_remnant=bool(v[16]), run_hard=bool(v[17]))
    if v[0] >= 3:
        s.update(screen=v[18], pt0=double(*v[19:21]), project=bool(v[21]),
                 dipoles=bool(v[22]), pdf=bool(v[23]), ordering=v[24])
    if v[0] >= 4:
        s.update(shared=double(*v[25:27]), ordered=bool(v[27]), fsr_ptmin=double(*v[28:30]))
    if v[0] >= 5:
        s.update(isr_cover=bool(v[30]))
    if v[0] >= 6:
        s.update({k: bool(v[POSITIONS[k]]) for k in ADDED[6]})
    if v[0] >= 7:
        s['shower_pdf'], s['evolution'] = divmod(v[34], 4)
    if v[0] >= 8:
        s['isr_shape'] = v[35]
    if v[0] >= 9:
        s['lattice'] = bool(v[36])
    if v[0] >= 10:
        s['label_average'] = bool(v[37])
    if v[0] >= 11:
        s['isr_control'] = v[38]
    return s


# What a row of an older version means for the settings it does not store:
# the later settings at the values that reproduce that build. Only the
# version 4 through 11 settings are implied (all off; an older row thus
# decodes offline with isr_control=0). Versions 1 and 2 also
# lack settings whose earlier behaviour no single later value reproduces.
IMPLIED = {v: {**{k: SETTINGS[k] for j in range(v+1, VERSION+1) for k in ADDED[j]},
               **({'shower_pdf': 0} if v < 7 else {})}
           for v in range(3, VERSION)}


def implied(values):
    """Decode a row including known implicit choices in older versions."""
    s = decode(values)
    for version, settings in IMPLIED.items():
        if s['version'] == version:
            s.update(settings)
    return s


def problem(values, current=False):
    """'' for a valid row of any known version (offline analysis of historical
    grids). With current=True, the Python mirror of deltar3_marker_problem of
    this build, which accepts only version VERSION."""
    values = list(values)
    version = values[0] if values else None
    if current and version != VERSION:
        return 'unsupported schema version'
    if version not in LENGTHS:
        return 'unsupported schema version'
    if len(values) != LENGTHS[version] or any(not -2**31 <= v < 2**31 for v in values):
        return f'not {LENGTHS[version]} int32 values'
    fields = VERSION_FIELDS[version]
    for name in DOUBLES:
        if name not in fields:
            continue
        hi = values[POSITIONS[name] + 1]
        if hi < 0:
            return f'{name} is negative or a negative zero'
        if (hi >> 20) & 2047 == 2047:
            return f'{name} is not finite'
    s = decode(values)
    # The ranges deltar_local.f accepts for deltar_mode=3 (pt0, shared and
    # fsr_ptmin need only to be finite and non-negative).
    if s['qcut'] <= 0:
        return 'qcut not positive'
    if s['ratio'] < 1:
        return 'ratio below 1'
    if s['density'] < 1:
        return 'density below 1'
    if any(values[POSITIONS[name]] not in (0, 1) for name in LOGICALS if name in fields):
        return 'logical field'
    for name, allowed in CHOICES.items():
        if name == 'ordering' and version == 3:
            allowed = (0, 1)
        if name in fields and s[name] not in allowed:
            return f'{name} not ' + ', '.join(map(str, allowed[:-1])) + f' or {allowed[-1]}'
    if version >= 4:
        if s['ordered'] and not s['sudakov_remnant']:
            return 'ordered requires sudakov_remnant'
        if s['fsr_ptmin'] > 0 and s['ordering'] == 0:
            return 'fsr_ptmin > 0 requires ordering=1 or 2'
    if version >= 6 and s['isr_restore'] and (
            s['pt0'] <= 0. or s['project'] or not s['sudakov_remnant']):
        return 'invalid isr_restore combination'
    if version >= 7 and s['shower_pdf']:
        if s['shower_pdf'] not in SHOWER_PDFS:
            return 'shower_pdf not 0, 1 or 2'
        if not s['evolution'] & 2 or s['run_hard'] or s['kl_sum']:
            return 'shower_pdf requires evolution=2 or 3, not run_hard, not kl_sum'
    if version >= 7 and s['evolution']:
        if not s['running'] or not s['ordering']:
            return 'shower inputs require running and evolution ordering'
        if s['evolution'] & 2 and not s['pdf']:
            return 'shower PDF evolution requires deltar_pdf'
    if version >= 8 and s['isr_shape'] and not s['isr_restore']:
        return 'isr_shape requires isr_restore'
    for name, required in REQUIRED.items():
        if name == 'kl_sum' and version >= FREE_KL_SUM:
            continue
        if s[name] != required:
            return f'deltar_mode=3 requires {name}={required}'
    if min(values[12:15]) < 1:
        return 'fold count below 1'
    if version >= 9 and s['lattice']:
        supported = LATTICE_RULES if version >= 11 else (LATTICE_FOLDS,)
        if s['folds'] not in supported:
            return 'lattice requires folds ' + ', '.join(' '.join(map(str, t)) for t in supported)
    if version >= 10 and s['label_average'] and (
            s['screen'] != 1 or not s['sudakov_remnant'] or s['ordered']):
        return 'label_average requires screen=1, sudakov_remnant, not ordered'
    if version >= 11 and s['isr_control'] and any(
            s[k] != v for k, v in CONTROL_NEEDS.items()):
        return CONTROL_RULE
    return ''


def marker_rows(grid):
    return [i for i, row in enumerate(grid.splitlines(True)) if row.split()[:2] == TAG.split()]


def read_marker(grid):
    """Integers of the IDE 18 row of grid text (None without one). Rows of
    every known version are returned; values[0] is the version."""
    rows = marker_rows(grid)
    if len(rows) > 1:
        raise ValueError(f'more than one {TAG} row')
    if not rows:
        return None
    values = [int(v) for v in grid.splitlines()[rows[0]].split()[2:]]
    if not values or values[0] not in LENGTHS:
        raise ValueError(f'{TAG} row has unknown version {values[0] if values else None}')
    if len(values) != LENGTHS[values[0]]:
        raise ValueError(f'{TAG} version {values[0]} row has {len(values)} fields')
    return values


def without_marker(grid):
    rows = set(marker_rows(grid))
    return ''.join(row for i, row in enumerate(grid.splitlines(True)) if i not in rows)


def with_row(grid, fields):
    """Put an IDE 18 row with the given text fields where the writer does:
    after the channel blocks and every other IDE row, before POL/VSU rows."""
    lines = without_marker(grid).splitlines(True)
    spe = [i for i, row in enumerate(lines) if row.split()[:1] == ['SPE']]
    if not spe:
        raise ValueError('mint_grids has no SPE row')
    at = spe[-1] + 2  # the virtual-fraction AVE row follows each SPE row
    while at < len(lines) and lines[at].split()[:1] == ['IDE']:
        at += 1
    row = TAG + ''.join(f' {v}' for v in fields) + '\n'
    return ''.join(lines[:at] + [row] + lines[at:])


def with_marker(grid, values):
    return with_row(grid, values)


def next_double(x):
    return struct.unpack('<d', struct.pack('<q', struct.unpack('<q', struct.pack('<d', x))[0] + 1))[0]


def altered(values, field):
    """Smallest change of one field: one ulp up for doubles, a flip for
    logicals, the next allowed value of an integer choice, another fold count
    or copy number."""
    v = list(values)
    k = POSITIONS[field]
    if field in DOUBLES:
        v[k:k + 2] = words(next_double(double(v[k], v[k + 1])))
    elif field == 'version':
        v[0] = HARD_VERSION + 1
    elif field in LOGICALS:
        v[k] = 1 - v[k]
    elif field in CHOICES:
        allowed = CHOICES[field]
        v[k] = allowed[(allowed.index(v[k]) + 1) % len(allowed)]
    else:  # copies and fold counts
        v[k] = 2 if v[k] == 1 else 1
    return v


def combiner():
    """aMCatNLOCmd of this checkout (ROOT is put on sys.path if needed), so
    the split-grid tests never skip for want of PYTHONPATH."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
    module = sys.modules['madgraph']
    if Path(module.__file__).resolve().parent != ROOT / 'madgraph':
        raise ImportError(f'madgraph imported from {module.__file__}, not from {ROOT}')
    return aMCatNLOCmd


def combine(directories, target):
    """The real amcatnlo_run_interface.combine_split_order_grids on the
    mint_grids of split jobs all_G1_<n> into target (named all_G1)."""
    aMCatNLOCmd = combiner()
    command = object.__new__(aMCatNLOCmd)
    command.stop_for_runweb = True
    jobs = [{'dirname': str(d), 'p_dir': 'P0_test', 'channel': '1'} for d in directories]
    for d in directories:
        (Path(d) / 'grid.MC_integer').write_text('AVE 1 2\n')
    Path(target).mkdir(exist_ok=True)
    command.combine_split_order_grids(jobs)
    return (Path(target) / 'mint_grids').read_text()


# ---------------------------------------------------------------- Fortran ---

PROCEDURES = ('s_copy_marker', 'write_grids_to_file', 'read_grids_from_file',
              'deltar_grid_marker', 'check_deltar_grid_marker', 'print_deltar_marker',
              'deltar3_grid_marker', 'deltar3_marker_problem', 'require_valid_deltar3_settings',
              'read_deltar3_grid_marker', 'check_deltar3_grid_marker', 'print_deltar3_marker')

STUB = '''module FKSParams
  implicit none
  logical :: use_poly_virtual=.true.
  integer :: VirtTrickSurrogate=0
  logical :: MCVirtualInS=.false., MCSumVirtualHelicities=.false.
  logical :: MCGroupHistoryRows=.false., MCSumHistoryFlows=.false.
  logical :: MCExplicitKLSum=.false., FKSExplicitSum=.true.
  integer :: MCHistoryScaleFolds=1, MCSFoldCopies=1
end module FKSParams

module mint_module
  use FKSParams
  implicit none
  integer, parameter :: ndimmax=5, nintegrals=3, maxchannels=2, n_ave_virt=1
  integer, parameter :: nintervals=4, nintervals_virt=2
  integer :: ncalls0=10, ndim=5, itmax=3, imode=1, n_ord_virt=1, nchans=2
  integer :: ifold(ndimmax)=1
  logical :: fixed_order=.false.
  double precision :: xgrid(0:nintervals,ndimmax,maxchannels)=0.25d0
  double precision :: ymax(nintervals,ndimmax,maxchannels)=2d0
  double precision :: ave_virt(nintervals_virt,ndimmax,0:n_ave_virt,maxchannels)=0.5d0
  double precision :: ymax_virt(0:maxchannels)=3d0
  double precision :: ans(nintegrals,0:maxchannels)=1d0, unc(nintegrals,0:maxchannels)=0.1d0
  integer :: nhits_in_grids(maxchannels)=4
  double precision :: channel_moment(maxchannels)=0.5d0
  integer(kind=8) :: channel_moment_calls(maxchannels)=7
  double precision :: virtual_fraction(maxchannels)=0.5d0
  double precision :: average_virtual(0:n_ave_virt,maxchannels)=0.25d0
  integer :: polyfit_rows=-1
  integer :: outer_marker(13)=0
  integer :: native_fxfx_marker(4)=0
  integer :: hard_marker(4)=0
  integer(8) :: hard_counts(3)=0
%(parameters)s
contains
%(procedures)s
  subroutine save_polyfit(unit)
    integer :: unit, k
    do k=1,nchans
       write(unit,'(a)') 'POL 1'
    enddo
    do k=1,nchans
       write(unit,'(a,i0,a)') 'POL ',k,'.5 0.25 0.125'
    enddo
  end subroutine save_polyfit
  subroutine init_polyfit(n,m,k,npoints)
    integer :: n,m,k,npoints
    polyfit_rows=npoints
  end subroutine init_polyfit
  subroutine restore_polyfit(unit)
    ! The rows after the IDE block must be exactly the POL rows.
    integer :: unit, k, ios
    character(len=256) :: row
    do k=1,2*nchans
       read(unit,'(a)',iostat=ios) row
       if (ios/=0.or.row(1:4)/='POL ') error stop 'HARNESS: POL tail misaligned'
    enddo
    read(unit,'(a)',iostat=ios) row
    if (ios==0) error stop 'HARNESS: rows after the POL tail'
  end subroutine restore_polyfit
  subroutine do_polyfit()
  end subroutine do_polyfit
  subroutine vs_reset
  end subroutine vs_reset
  subroutine vs_write_grids(unit,n)
    integer :: unit,n
  end subroutine vs_write_grids
  subroutine vs_read_grids(unit,n,flag)
    integer :: unit,n
    logical :: flag
  end subroutine vs_read_grids
  subroutine initplot()
  end subroutine initplot
  subroutine close_run_zero_res
  end subroutine close_run_zero_res
end module mint_module

program grid18_harness
! stdin: action imode fixed_order deltar_mode qcut ratio density running
!        virtual_in_s explicit_sum kl_sum copies fold_xi fold_y fold_phi
!        strength cap kernel sudakov_remnant run_hard
!        screen pt0 project dipoles pdf ordering shared ordered fsr_ptmin isr_cover
!        isr_restore hf_guard born_scales evolution isr_shape lattice label_average
!        isr_control shower_pdf
! (older mint_module.f90 versions ignore the settings they do not know)
  use mint_module
  implicit none
  character(len=8) :: action
  integer :: deltar_mode,deltar_trials,deltar_profile,folds(3),deltar_kernel
  integer :: deltar_screen,deltar_ordering,deltar_evolution,deltar_isr_shape
  integer :: deltar_isr_control,deltar_shower_pdf
  double precision :: deltar_strength,deltar_cap,deltar_qfactor
  double precision :: deltar_qcut,deltar_ratio,deltar_density,deltar_pt0
  double precision :: deltar_shared,deltar_fsr_ptmin
  logical :: deltar_damping,deltar_guard,deltar_running
  logical :: deltar_sudakov_remnant,deltar_run_hard
  logical :: deltar_project,deltar_dipoles,deltar_pdf,deltar_ordered,deltar_isr_cover
  logical :: deltar_isr_restore,deltar_hf_guard,deltar_born_scales,deltar_lattice
  logical :: deltar_label_average
  common /c_deltar_mode/ deltar_mode
  common /c_deltar_strength/ deltar_strength
  common /c_deltar_cap/ deltar_cap
  common /c_deltar_qfactor/ deltar_qfactor
  common /c_deltar_trials/ deltar_trials
  common /c_deltar_damping/ deltar_damping
  common /c_deltar_guard/ deltar_guard
  common /c_deltar_profile/ deltar_profile
  common /c_deltar_qcut/ deltar_qcut
  common /c_deltar_ratio/ deltar_ratio
  common /c_deltar_density/ deltar_density
  common /c_deltar_running/ deltar_running
  common /c_deltar_kernel/ deltar_kernel
  common /c_deltar_sudakov_remnant/ deltar_sudakov_remnant
  common /c_deltar_run_hard/ deltar_run_hard
  common /c_deltar_screen/ deltar_screen
  common /c_deltar_pt0/ deltar_pt0
  common /c_deltar_project/ deltar_project
  common /c_deltar_dipoles/ deltar_dipoles
  common /c_deltar_pdf/ deltar_pdf
  common /c_deltar_ordering/ deltar_ordering
  common /c_deltar_shared/ deltar_shared
  common /c_deltar_ordered/ deltar_ordered
  common /c_deltar_fsr_ptmin/ deltar_fsr_ptmin
  common /c_deltar_isr_cover/ deltar_isr_cover
  common /c_deltar_isr_restore/ deltar_isr_restore
  common /c_deltar_hf_guard/ deltar_hf_guard
  common /c_deltar_born_scales/ deltar_born_scales
  common /c_deltar_evolution/ deltar_evolution
  common /c_deltar_shower_pdf/ deltar_shower_pdf
  common /c_deltar_isr_shape/ deltar_isr_shape
  common /c_deltar_lattice/ deltar_lattice
  common /c_deltar_label_average/ deltar_label_average
  common /c_deltar_isr_control/ deltar_isr_control
  deltar_qfactor=2.5d0
  deltar_trials=4
  deltar_damping=.true.
  deltar_guard=.true.
  deltar_profile=3
  read(*,*) action,imode,fixed_order,deltar_mode,deltar_qcut,deltar_ratio,deltar_density, &
       deltar_running,MCVirtualInS,FKSExplicitSum,MCExplicitKLSum,MCSFoldCopies,folds, &
       deltar_strength,deltar_cap,deltar_kernel,deltar_sudakov_remnant,deltar_run_hard, &
       deltar_screen,deltar_pt0,deltar_project,deltar_dipoles,deltar_pdf,deltar_ordering, &
       deltar_shared,deltar_ordered,deltar_fsr_ptmin,deltar_isr_cover, &
       deltar_isr_restore,deltar_hf_guard,deltar_born_scales,deltar_evolution,deltar_isr_shape, &
       deltar_lattice,deltar_label_average,deltar_isr_control,deltar_shower_pdf
  ifold(ndim-2)=folds(1)*MCSFoldCopies
  ifold(ndim-1)=folds(2)
  ifold(ndim)=folds(3)
  if (action=='write') then
     call write_grids_to_file
     write(*,'(a)') 'HARNESS WROTE'
  else
     call read_grids_from_file
     if (polyfit_rows/=1) error stop 'HARNESS: POL count rows not read'
     write(*,'(a)') 'HARNESS READ'
  endif
end program grid18_harness
'''


def extract(source, name):
    match = re.search(rf'(?ms)^  (?:subroutine|function) {name}\b.*?^  end (?:subroutine|function) {name}\s*$',
                      source)
    if not match:
        raise ValueError(f'{name} not found in mint_module.f90')
    return match[0]


def harness_source(mint=MINT):
    source = Path(mint).read_text()
    parameters = '\n'.join(re.findall(r'(?m)^  integer, parameter, \w+ :: (?:deltar_marker_len|deltar3_marker_len|deltar3_schema_hard|deltar_lattice_\w+).*$',
                                      source))
    parameters = re.sub(r', (?:private|public) ::', ' ::', parameters)
    procedures = PROCEDURES
    if 'function deltar_lattice_rule(' in source:
        procedures += ('deltar_lattice_rule',)
    return STUB % {'parameters': parameters,
                   'procedures': '\n\n'.join(extract(source, p) for p in procedures)}


def build_harness(directory, mint=MINT):
    compiler = shutil.which('gfortran')
    if compiler is None:
        raise FileNotFoundError('gfortran')
    directory = Path(directory)
    (directory / 'grid18_harness.f90').write_text(harness_source(mint))
    subprocess.run(['nice', compiler, '-O', '-fno-common', '-Wall', '-Wno-unused-dummy-argument',
                    '-ffpe-trap=invalid,zero,overflow', 'grid18_harness.f90', '-o', 'grid18_harness'],
                   cwd=directory, check=True, capture_output=True, text=True)
    return directory / 'grid18_harness'


def fortran_logical(x):
    return '.true.' if x else '.false.'


def run_harness(binary, directory, action, imode, mode, s=SETTINGS, fixed_order=False,
                strength=0.0, cap=0.0):
    """Run the harness in directory (holding mint_grids for a read). Settings
    missing from s take their SETTINGS values."""
    s = {**SETTINGS, **s}
    fields = [action, imode, fortran_logical(fixed_order), mode,
              repr(float(s['qcut'])), repr(float(s['ratio'])), repr(float(s['density'])),
              fortran_logical(s['running']), fortran_logical(s['virtual_in_s']),
              fortran_logical(s['explicit_sum']), fortran_logical(s['kl_sum']), s['copies'],
              *s['folds'], repr(float(strength)), repr(float(cap)), s['kernel'],
              fortran_logical(s['sudakov_remnant']), fortran_logical(s['run_hard']),
              s['screen'], repr(float(s['pt0'])), fortran_logical(s['project']),
              fortran_logical(s['dipoles']), fortran_logical(s['pdf']), s['ordering'],
              repr(float(s['shared'])), fortran_logical(s['ordered']),
              repr(float(s['fsr_ptmin'])), fortran_logical(s['isr_cover']),
              *(fortran_logical(s[k]) for k in ADDED[6]), s['evolution'], s['isr_shape'],
              fortran_logical(s['lattice']), fortran_logical(s['label_average']),
              s['isr_control'], s['shower_pdf']]
    text = ' '.join(str(f) for f in fields) + '\n'
    return subprocess.run([str(binary)], cwd=directory, input=text, capture_output=True,
                          text=True, timeout=60)


def stops(result):
    """Known stop messages in a run's output (stdout and stderr)."""
    out = result.stdout + result.stderr
    return [m for m in MESSAGES if m in out]
