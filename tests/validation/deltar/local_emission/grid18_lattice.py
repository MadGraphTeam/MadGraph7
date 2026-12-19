"""MINT radiation folds with and without deltar_lattice: Fortran harness.

build_sampler() compiles get_random_x (with its entry get_random_x_next_fold),
nextlexi and, when present, deltar_lattice_on, extracted from a
mint_module.f90, into a stub module with a small driver. The driver draws
points as MINT does at steps 1 and 2 (get_random_x, then
get_random_x_next_fold over every fold in nextlexi order) and prints, for
each fold, the base cells, offsets, visited cells, coordinates and Jacobian.
Doubles are printed as their 64-bit patterns so that two builds can be
compared bit for bit, and Python can repeat the arithmetic exactly.

The same driver builds around an older mint_module.f90 (for instance the
committed one, without deltar_lattice), which ignores the lattice inputs.

deltar_lattice (dev/notes/amcatnlo_deltar, validation/studies/best) replaces
the default 4 x 4 x 2 Cartesian folds of (xi, y, phi) at fixed Born by a shifted
rank-one lattice: with t = (ncell - 1 + rand) * ifold, uniform on [0, 32),
fold j = (k_xi - 1) + 4 (k_y - 1) + 16 (k_phi - 1) visits the cell
1 + mod(int(t) + g j, 32) at the offset t - int(t), g = (1, 7, 9).
"""
from pathlib import Path
import re
import shutil
import struct
import subprocess

import grid18_tools as g

POINTS = 32
FOLDS = (4, 4, 2)
STRIDE = (1, 4, 16)
GENERATOR = (1, 7, 9)
NDIM = 5            # two Born variables, then xi, y and phi
STOP = 'DeltaR lattice: unsupported folds, MCSFoldCopies or grid'

PROCEDURES = ('get_random_x', 'nextlexi')
OPTIONAL = ('deltar_lattice_on', 'deltar_lattice_rule')

STUB = '''module FKSParams
  implicit none
  logical :: use_poly_virtual=.false.
  integer :: MCSFoldCopies=1
end module FKSParams

module mint_module
  use FKSParams
  implicit none
  integer, parameter :: ndimmax=6, nintervals=32, maxchannels=1
  integer :: ndim=%(ndim)d, imode=1, n_ord_virt=0, ichan=1, nint_used=32
  integer :: ifold(ndimmax)=1, icell(ndimmax)=0, ncell(ndimmax)=0
  integer :: nhits(nintervals,ndimmax,maxchannels)=0
  logical :: fixed_order=.false., even_rn=.false., born_spread_calibrating=.false.
  double precision :: xgrid(0:nintervals,ndimmax,maxchannels)=0d0
  double precision :: rand(ndimmax)=0d0, vol_chan=1d0, wgt_mult=1d0
  double precision :: polyfit(0:2)=0d0
  integer :: draw_seed=12345
%(parameters)s
contains
%(procedures)s
  double precision function ran3(even)
    ! Deterministic stand-in (Park-Miller), identical in every build.
    logical :: even
    draw_seed=int(mod(16807_8*int(draw_seed,8),2147483647_8))
    ran3=dble(draw_seed)/2147483647d0
  end function ran3
  subroutine get_ave_virt(x,k)
    double precision :: x(ndimmax)
    integer :: k
  end subroutine get_ave_virt
  subroutine get_polyfit(c,k,x,p)
    integer :: c,k
    double precision :: x(:),p
  end subroutine get_polyfit
end module mint_module

program lattice_sampler
! stdin: deltar_mode lattice imode fixed_order copies nint fold_xi fold_y
!        fold_phi draws seed, then xgrid(0:nint,kdim) for kdim=1..ndim
! (older mint_module.f90 builds ignore deltar_mode and lattice)
  use mint_module
  implicit none
  integer :: deltar_mode,folds(3),draws,idraw,iret,kfold(ndimmax),kdim,nint,k
  logical :: deltar_lattice
  double precision :: x(ndimmax),vol
  common /c_deltar_mode/ deltar_mode
  common /c_deltar_lattice/ deltar_lattice
  read(*,*) deltar_mode,deltar_lattice,imode,fixed_order,MCSFoldCopies,nint,folds,draws,draw_seed
  nint_used=nint
  do kdim=1,ndim
     read(*,*) (xgrid(k,kdim,1),k=0,nint)
  enddo
  ifold(1:ndim)=1
  ifold(ndim-2)=folds(1)*MCSFoldCopies
  ifold(ndim-1)=folds(2)
  ifold(ndim)=folds(3)
  do idraw=1,draws
     call get_random_x(x,vol,kfold)
     do
        write(*,'(a,*(1x,i0))') 'F',idraw,kfold(1:ndim),ncell(1:ndim),icell(1:ndim)
        write(*,'(a,*(1x,z16.16))') 'X',rand(1:ndim),x(1:ndim),vol
        if (imode==0) exit
        call nextlexi(ifold,kfold,iret)
        if (iret/=0) exit
        call get_random_x_next_fold(x,vol,kfold)
     enddo
  enddo
  write(*,'(a)') 'SAMPLER DONE'
end program lattice_sampler
'''


def bits(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]


def from_bits(text):
    return struct.unpack('<d', struct.pack('<Q', int(text, 16)))[0]


def sampler_source(source):
    """The driver around the sampling procedures of mint_module.f90 text."""
    parameters = '\n'.join(re.sub(r', (?:private|public) ::', ' ::', p) for p in
                           re.findall(r'(?m)^  integer, parameter, \w+ :: deltar_lattice_\w+.*$',
                                      source))
    names = PROCEDURES + tuple(n for n in OPTIONAL
                               if re.search(rf'(?m)^  (?:logical )?function {n}\(', source))
    procedures = []
    for name in names:
        match = re.search(rf'(?ms)^  (?:(?:logical )?function|subroutine) {name}\b.*?'
                          rf'^  end (?:subroutine|function) {name}\s*$', source)
        if not match:
            raise ValueError(f'{name} not found in mint_module.f90')
        procedures.append(match[0])
    return STUB % {'ndim': NDIM, 'parameters': parameters,
                   'procedures': '\n\n'.join(procedures)}


def build_sampler(directory, source=None):
    """Compile the sampler around source (text; default: this checkout).
    Contraction to fused multiply-adds is off, so Python can repeat the
    arithmetic bit for bit."""
    compiler = shutil.which('gfortran')
    if compiler is None:
        raise FileNotFoundError('gfortran')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = g.MINT.read_text() if source is None else source
    (directory / 'lattice_sampler.f90').write_text(sampler_source(text))
    subprocess.run(['nice', compiler, '-O', '-ffp-contract=off', '-fno-common', '-Wall',
                    '-Wno-unused-dummy-argument', '-Wno-unused-variable',
                    '-ffpe-trap=invalid,zero,overflow', 'lattice_sampler.f90',
                    '-o', 'lattice_sampler'],
                   cwd=directory, check=True, capture_output=True, text=True)
    return directory / 'lattice_sampler'


def committed_source(revision='HEAD'):
    """mint_module.f90 of a git revision of this checkout (None if absent)."""
    shown = subprocess.run(['git', '-C', str(g.ROOT), 'show',
                            f'{revision}:{g.MINT.relative_to(g.ROOT).as_posix()}'],
                           capture_output=True, text=True)
    return None if shown.returncode else shown.stdout


def grids(kind='power', nint=POINTS):
    """xgrid(0:nint, kdim) of every dimension: 'uniform', or 'power'
    (a different importance map in each dimension)."""
    rows = []
    for kdim in range(1, NDIM + 1):
        if kind == 'uniform':
            rows.append([k / nint for k in range(nint + 1)])
        else:
            p = 0.55 + 0.3 * kdim
            rows.append([0.0] + [(k / nint) ** p for k in range(1, nint)] + [1.0])
    return rows


def run_sampler(binary, mode=3, lattice=True, imode=1, fixed_order=False, copies=1,
                folds=FOLDS, draws=4, seed=12345, grid=None, nint=POINTS):
    grid = grids(nint=nint) if grid is None else grid
    head = [mode, g.fortran_logical(lattice), imode, g.fortran_logical(fixed_order), copies,
            nint, *folds, draws, seed]
    text = ' '.join(map(str, head)) + '\n' + ''.join(
        ' '.join(repr(float(v)) for v in row) + '\n' for row in grid)
    return subprocess.run([str(binary)], input=text, capture_output=True, text=True, timeout=120)


def parse(result):
    """One dict per fold: draw, kfold, ncell, icell (lists over kdim), and
    rand, x (floats) and vol."""
    if result.returncode or 'SAMPLER DONE' not in result.stdout:
        raise RuntimeError(result.stdout[-1000:] + result.stderr[-1000:])
    folds, lines = [], result.stdout.splitlines()
    for a, b in zip(lines[0::2], lines[1::2]):
        if a == 'SAMPLER DONE':
            break
        f, w = a.split(), b.split()
        assert f[0] == 'F' and w[0] == 'X', (a, b)
        ints = [int(v) for v in f[2:]]
        vals = [from_bits(v) for v in w[1:]]
        folds.append(dict(draw=int(f[1]), kfold=ints[:NDIM], ncell=ints[NDIM:2 * NDIM],
                          icell=ints[2 * NDIM:], rand=vals[:NDIM], x=vals[NDIM:2 * NDIM],
                          vol=vals[2 * NDIM], raw=(a, b)))
    return folds


def lattice_index(kfold):
    return sum((k - 1) * s for k, s in zip(kfold[NDIM - 3:], STRIDE))


def expected_fold(fold, grid, ifold, nint=POINTS, lattice=True):
    """(icell, x, vol) of one fold, repeating the Fortran arithmetic in the
    same order (Python floats are IEEE doubles)."""
    icell, x = [], []
    vol = 1.0 / 1.0 * 1.0
    j = lattice_index(fold['kfold'])
    for kdim in range(NDIM):
        nintcurr = nint // ifold[kdim]
        if lattice and kdim >= NDIM - 3:
            t = (fold['ncell'][kdim] - 1 + fold['rand'][kdim]) * ifold[kdim]
            cell = 1 + (int(t) + GENERATOR[kdim - NDIM + 3] * j) % POINTS
            u = t - int(t)
        else:
            cell = fold['ncell'][kdim] + (fold['kfold'][kdim] - 1) * nintcurr
            u = fold['rand'][kdim]
        dx = grid[kdim][cell] - grid[kdim][cell - 1]
        vol = vol * dx * nintcurr
        icell.append(cell)
        x.append(grid[kdim][cell - 1] + u * dx)
    return icell, x, vol
