"""DeltaR mode 3 (IDE 18) mint_grids marker: Python mirror and Fortran harness.

The row is written by write_grids_to_file for deltar_mode=3 stage-1 grids
(imode>=1, not fixed order) and checked by read_grids_from_file at imode=2:

    IDE 18 version qcut(2) ratio(2) density(2) running virtual_in_s
           explicit_sum kl_sum copies fold_xi fold_y fold_phi
           kernel sudakov_remnant run_hard

This is version 2. Version 1 rows (written before deltar_kernel,
deltar_sudakov_remnant and deltar_run_hard existed) stop at fold_phi. The
Fortran reader refuses them, so such grids never generate with a newer build,
but read_marker, decode and problem still accept them for offline analysis of
historical runs (signs.py); problem(values, current=True) mirrors the
Fortran reader of this build instead.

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

TAG = 'IDE 18'
VERSION = 2
# Row length (integers after the tag) of every schema version so far.
LENGTHS = {1: 15, 2: 18}
LENGTH = LENGTHS[VERSION]
FIELDS = ('version', 'qcut', 'ratio', 'density', 'running', 'virtual_in_s',
          'explicit_sum', 'kl_sum', 'copies', 'fold_xi', 'fold_y', 'fold_phi',
          'kernel', 'sudakov_remnant', 'run_hard')
# Fields of each version (version 1 lacks the last three).
VERSION_FIELDS = {1: FIELDS[:12], 2: FIELDS}
DOUBLES = ('qcut', 'ratio', 'density')
LOGICALS = ('running', 'virtual_in_s', 'explicit_sum', 'kl_sum', 'sudakov_remnant', 'run_hard')
KERNELS = (0, 1, 2)
# Settings mode 3 requires; anything else is an invalid row.
REQUIRED = {'virtual_in_s': True, 'explicit_sum': True, 'kl_sum': False, 'copies': 1}

# Stop messages of mint_module.f90 (substrings).
MISSING = 'DeltaR mode 3 marker (IDE 18) missing from mint_grids'
UNEXPECTED = 'DeltaR mode 3 (IDE 18) grids used without deltar_mode=3'
DIFFERENT = 'DeltaR mode 3 settings differ from mint_grids'
MALFORMED = 'Malformed DeltaR mode 3 (IDE 18) row'
DUPLICATE = 'more than one DeltaR mode 3 (IDE 18) row'
VERSIONED = 'Unsupported DeltaR mode 3 (IDE 18) schema version'
INVALID = 'Invalid DeltaR mode 3 (IDE 18) row'
SETTINGS_INVALID = 'Invalid DeltaR mode 3 settings for the IDE 18 grid marker'
MESSAGES = (MISSING, UNEXPECTED, DIFFERENT, MALFORMED, DUPLICATE, VERSIONED, INVALID,
            SETTINGS_INVALID)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MINT = ROOT / 'Template/NLO/SubProcesses/mint_module.f90'
RUN_INC = ROOT / 'Template/NLO/Source/run.inc'

# run.inc commons each mode 3 input is read from (all in c_deltar_<name>).
INPUTS = ('deltar_mode', 'deltar_qcut', 'deltar_ratio', 'deltar_density', 'deltar_running',
          'deltar_kernel', 'deltar_sudakov_remnant', 'deltar_run_hard')

# kernel, sudakov_remnant and run_hard at their setrun.f defaults.
SETTINGS = {'qcut': 1.0, 'ratio': 1.5, 'density': 1.0, 'running': False,
            'virtual_in_s': True, 'explicit_sum': True, 'kl_sum': False, 'copies': 1,
            'folds': (1, 1, 1), 'kernel': 0, 'sudakov_remnant': False, 'run_hard': True}


def words(x):
    """Fortran transfer(double, int32(2)) on a little-endian machine."""
    return list(struct.unpack('<ii', struct.pack('<d', x)))


def double(lo, hi):
    return struct.unpack('<d', struct.pack('<ii', lo, hi))[0]


def encode(s, version=VERSION):
    """IDE 18 fields of settings s (with the writer's +0 canonicalization).
    version=1 gives the row a version 1 build wrote for the same settings."""
    if version not in LENGTHS:
        raise ValueError(f'unknown {TAG} version {version}')
    s = {**SETTINGS, **s}
    row = [version]
    for name in DOUBLES:
        row += words(0.0 if s[name] == 0 else s[name])
    row += [int(s['running']), int(s['virtual_in_s']), int(s['explicit_sum']),
            int(s['kl_sum']), s['copies']]
    row += list(s['folds'])
    if version >= 2:
        row += [s['kernel'], int(s['sudakov_remnant']), int(s['run_hard'])]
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
    for k, name in enumerate(DOUBLES):
        hi = values[2 + 2 * k]
        if hi < 0:
            return f'{name} is negative or a negative zero'
        if (hi >> 20) & 2047 == 2047:
            return f'{name} is not finite'
    s = decode(values)
    # The ranges deltar_local.f accepts for deltar_mode=3.
    if s['qcut'] <= 0:
        return 'qcut not positive'
    if s['ratio'] < 1:
        return 'ratio below 1'
    if s['density'] < 1:
        return 'density below 1'
    if any(v not in (0, 1) for v in values[7:11] + values[16:18]):
        return 'logical field'
    if version >= 2 and values[15] not in KERNELS:
        return 'kernel not 0, 1 or 2'
    for name, required in REQUIRED.items():
        if s[name] != required:
            return f'deltar_mode=3 requires {name}={required}'
    if min(values[12:15]) < 1:
        return 'fold count below 1'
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
    """Smallest change of one field: one ulp for doubles, a flip for logicals,
    the next allowed fold count."""
    v = list(values)
    if field in DOUBLES:
        k = 1 + 2 * DOUBLES.index(field)
        v[k:k + 2] = words(next_double(double(v[k], v[k + 1])))
    elif field == 'version':
        v[0] += 1
    elif field in LOGICALS:
        k = FIELDS.index(field) + 3  # after the three doubles' second words
        v[k] = 1 - v[k]
    elif field == 'copies':
        v[11] = 2 if v[11] == 1 else 1
    elif field == 'kernel':
        v[15] = (v[15] + 1) % len(KERNELS)
    else:
        k = 12 + ('fold_xi', 'fold_y', 'fold_phi').index(field)
        v[k] = 2 if v[k] == 1 else 1
    return v


def combine(directories, target):
    """The real amcatnlo_run_interface.combine_split_order_grids on the
    mint_grids of split jobs all_G1_<n> into target (named all_G1)."""
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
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
  use mint_module
  implicit none
  character(len=8) :: action
  integer :: deltar_mode,deltar_trials,deltar_profile,folds(3),deltar_kernel
  double precision :: deltar_strength,deltar_cap,deltar_qfactor
  double precision :: deltar_qcut,deltar_ratio,deltar_density
  logical :: deltar_damping,deltar_guard,deltar_running
  logical :: deltar_sudakov_remnant,deltar_run_hard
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
  deltar_qfactor=2.5d0
  deltar_trials=4
  deltar_damping=.true.
  deltar_guard=.true.
  deltar_profile=3
  read(*,*) action,imode,fixed_order,deltar_mode,deltar_qcut,deltar_ratio,deltar_density, &
       deltar_running,MCVirtualInS,FKSExplicitSum,MCExplicitKLSum,MCSFoldCopies,folds, &
       deltar_strength,deltar_cap,deltar_kernel,deltar_sudakov_remnant,deltar_run_hard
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
    parameters = '\n'.join(re.findall(r'(?m)^  integer, parameter, \w+ :: (?:deltar_marker_len|deltar3_marker_len).*$',
                                      source))
    parameters = re.sub(r', (?:private|public) ::', ' ::', parameters)
    return STUB % {'parameters': parameters,
                   'procedures': '\n\n'.join(extract(source, p) for p in PROCEDURES)}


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
              fortran_logical(s['sudakov_remnant']), fortran_logical(s['run_hard'])]
    text = ' '.join(str(f) for f in fields) + '\n'
    return subprocess.run([str(binary)], cwd=directory, input=text, capture_output=True,
                          text=True, timeout=60)


def stops(result):
    """Known stop messages in a run's output (stdout and stderr)."""
    out = result.stdout + result.stderr
    return [m for m in MESSAGES if m in out]
