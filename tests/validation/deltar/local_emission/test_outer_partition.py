"""Exercise the mode 3 outer cut with native boosting, FJCORE and signed rows."""
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid18_tools as grid


@pytest.fixture(scope="module")
def partition(tmp_path_factory):
    if not all(shutil.which(tool) for tool in ("gfortran", "g++")):
        pytest.skip("requires gfortran and g++")
    work = tmp_path_factory.mktemp("outer")
    src = grid.MINT.parent
    fj = src.parent / "Source/FJCORE"
    text = (src / "deltar_local.f").read_text()
    start = text.index("      subroutine outer_partition(")
    end = text.index("\n", text.index("      end subroutine outer_partition", start))
    setup = text[text.index("      if (.not.ieee_is_finite(deltar_outer_ptj)"):
                 text.index("      if (.not.MCVirtualInS", text.index("      subroutine local_setup("))]
    (work / "nexternal.inc").write_text("      integer,parameter :: nexternal=5,nincoming=2\n")
    (work / "run.inc").write_text("""
      integer deltar_outer_sample,ickkw
      logical fxfx_delta
      double precision deltar_outer_ptj
      common /run/ deltar_outer_ptj,deltar_outer_sample,ickkw,fxfx_delta
""")
    (work / "cuts.inc").write_text("""
      integer maxjetflavor
      double precision ptj,jetalgo,jetradius,etaj
      common /cuts/ ptj,jetalgo,jetradius,etaj,maxjetflavor
""")
    (work / "driver.f").write_text("""
      module mint_module
      double precision outer_norms(2,5),fx_passive(2,3,3)
      end module
      module weight_lines
      integer,parameter :: icontr=3
      integer :: first_kind(3)=[1,2,0],first_term(3)=0
      integer niproc(3),parton_pdg(5,4,3),itype(3),ifold_cnt(3)
      integer,allocatable :: outer_class(:,:)
      integer parton_pdg_uborn(5,4,3),nFKS(3)
      double precision unwgt(4,3),wgts(1,3),momenta(0:3,5,3),y_bst(3)
      end module
      module deltar_hard
      logical,parameter :: hard_active=.false.
      contains
      subroutine hard_audit(term,flavour,row,kind,class,w)
      integer,intent(in) :: term,flavour,row,kind,class
      double precision,intent(in) :: w
      error stop 'unexpected hard sum in the outer cut fixture'
      end subroutine
      end module
      module local
      use ieee_arithmetic
      use deltar_hard, only: hard_active
      double precision first_norms(6),hard
      integer :: fx_projected=0
      integer,allocatable :: fx_real(:,:)
      double precision,allocatable :: outer_born(:,:)
      contains
""" + text[start:end] + """
      end module
      program check
      use iso_fortran_env, only: int32
      use mint_module
      use weight_lines
      use local
      implicit none
      include 'run.inc'
      include 'cuts.inc'
      integer i,outer_marker(13),etoi(2,2)
      logical outer_active,have_empty
      read(*,*) deltar_outer_sample,ptj,deltar_outer_ptj,jetalgo,jetradius,etaj,maxjetflavor,ickkw,fxfx_delta
""" + setup + """
      write(*,*) 'marker',outer_marker
      allocate(outer_born(0:3,4))
      outer_born=0d0
      hard=1d0
      read(*,*) y_bst(1),momenta(:,3:5,1),y_bst(3),outer_born(:,3:4),have_empty
! S0 has different kinematics from the real rows. The last PDG is
! padding, not an extra jet. Projected flavour 1 maps to Born row 2.
      nFKS(3)=2
      etoi(:,1)=[1,2]
      etoi(:,2)=[2,1]
      parton_pdg_uborn(:,1,3)=[21,21,-4,21,21]
      parton_pdg_uborn(:,2,3)=[21,21,-4,23,21]
      y_bst(2)=y_bst(1)
      momenta(:,1:2,1)=0d0
      momenta(:,:,2)=momenta(:,:,1)
      niproc=[4,4,2]
      itype=[1,1,2]
      ifold_cnt=[2,1,0]
      do i=1,2
         parton_pdg(:,1,i)=[21,-1,21,-3,5]
         parton_pdg(:,2,i)=[21,-1,-1,2,23]
         parton_pdg(:,3,i)=[21,-1,21,-4,21]
         parton_pdg(:,4,i)=23
      enddo
      unwgt(:,1)=[5,-3,-7,0]
      unwgt(:,2)=[-2,6,4,0]
      unwgt(:,3)=[3,-1,0,0]
      wgts(1,:)=sum(unwgt,dim=1)
      first_norms=[2,4,-5,15,8,12]
      if (.not.have_empty) then
         deallocate(outer_born)
         hard=0d0
         niproc(3)=0
         nFKS(3)=0
         first_norms(1:2)=0d0
         unwgt(:,3)=0d0
         wgts(1,3)=0d0
      endif
      call outer_partition(merge(3,0,have_empty),etoi)
      write(*,*) 'classes',outer_class
      write(*,*) 'norms',outer_norms
      write(*,*) 'weights',unwgt
      write(*,*) 'sums',wgts
      end
""")
    # Disable only timing in the native wrapper.
    shutil.copy(src / "fastjet_wrapper.f", work)
    (work / "timing_variables.inc").write_text("      logical,parameter :: timing_sampled=.false.\n")
    subprocess.run(["g++", "-std=c++17", "-c", fj / "fjcore.cc",
                    fj / "fastjetfortran_madfks_core.cc"], cwd=work, check=True)
    subprocess.run(["gfortran", "-fcheck=all", "-ffixed-line-length-132", "driver.f",
                    src / "boostwdir2.f", "fastjet_wrapper.f", "fjcore.o",
                    "fastjetfortran_madfks_core.o", "-lstdc++", "-o", "check"], cwd=work, check=True)

    def run(jets=(), sample=0, inner=20., outer=30., algo=-1., radius=0.4, eta=2.5,
            flavours=4, boost=0., merging=0, fxfx=False, error=None,
            born=((35., 0., 0.), (25., 2., 0.)), born_boost=0., have_empty=True):
        settings = [sample, inner, outer, algo, radius, eta, flavours, merging, fxfx]
        momenta = []
        for rapidity, legs in ((boost, jets), (born_boost, born)):
            momenta.append(rapidity)
            for pt, phi, y in legs:
                momenta.extend([pt * math.cosh(y), pt * math.cos(phi),
                                pt * math.sin(phi), pt * math.sinh(y)])
        momenta.append(have_empty)
        result = subprocess.run(["./check"], cwd=work, text=True, capture_output=True,
                                input=" ".join(map(str, settings)) + "\n" + " ".join(map(str, momenta)) + "\n")
        if error:
            assert result.returncode and error in result.stderr
            return
        assert result.returncode == 0, result.stderr
        rows = {}
        for line in result.stdout.splitlines():
            values = line.split()
            if values and values[0] in ("classes", "norms", "weights", "sums", "marker"):
                rows[values[0]] = list(map(float, values[1:]))
        words = [w for x in (inner, outer, algo, radius, eta) for w in grid.words(x)]
        assert rows["marker"] == ([2 if sample >= 4 else 1, sample, flavours, *words] if sample else [0] * 13)
        return rows
    return run


@pytest.mark.parametrize("sample", range(4))
@pytest.mark.parametrize("flavours", [4, 5])
def test_signed_partition(partition, sample, flavours):
    # The fifth leg changes the required jet count from one to two.
    rows = partition([(30., 0., 0.), (10., 2., 0.), (8., -2., 0.)], sample, flavours=flavours)
    real = [1 if flavours == 4 else 2, 1, 2, 0]
    classes = real * 2 + [3, 3, 0, 0]
    assert rows["classes"] == classes
    assert rows["norms"] == ([2, 4, 2, 8, 4, 8, -7, 7, 4, 4] if flavours == 4
                             else [2, 4, -3, 3, 6, 6, -2, 12, 2, 6])
    weights = [5, -3, -7, 0, -2, 6, 4, 0, 3, -1, 0, 0]
    kept = [w if sample in (0, c) else 0 for c, w in zip(classes, weights)]
    assert rows["weights"] == kept
    assert rows["sums"] == [sum(kept[i:i+4]) for i in (0, 4, 8)]


@pytest.mark.parametrize("pt,boost,expected", [
    (math.nextafter(30., 0.), 0., 2), (30., 0., 1), (31., -1., 2), (31., 1., 1)])
def test_lab_cut(partition, pt, boost, expected):
    rows = partition([(pt, 0., 2.), (5., 2., 0.), (6., -2., 0.)], boost=boost)
    assert rows["classes"][:3] == [expected, expected, 2]


@pytest.mark.parametrize("algo,radius,expected", [(-1., .4, 2), (0., .4, 1), (1., .4, 1), (1., .2, 2)])
def test_clustering(partition, algo, radius, expected):
    # At R=.4 anti-kt attaches the soft leg to the hardest jet. kt and
    # Cambridge/Aachen attach it to the closer 28 GeV leg, lifting it above 30.
    rows = partition([(100., 0., 0.), (28., .60, 0.), (5., .34, 0.)],
                     sample=1, algo=algo, radius=radius)
    assert rows["classes"][:3] == [1, 1, expected]


@pytest.mark.parametrize("settings", [
    dict(sample=-1), dict(sample=6), dict(sample=1, outer=0.), dict(outer=-1.),
    dict(outer=math.nan), dict(outer=math.inf)])
def test_invalid_settings(partition, settings):
    partition(**settings, error="invalid outer jet partition")


@pytest.mark.parametrize("settings", [
    dict(inner=0.), dict(outer=19.), dict(outer=20., sample=2), dict(outer=20., sample=5),
    dict(merging=1), dict(fxfx=True)])
def test_incompatible_settings(partition, settings):
    partition(**settings, error="need an unmerged jet sample")


@pytest.mark.parametrize("born,boost,passing", [
    ([(30., 0., 0.), (25., 2., 0.)], 0., [3, 0]),
    ([(29., 0., 0.), (35., 2., 0.)], 0., [0, 0]),
    ([(31., 0., 0.), (35., 2., 0.)], 0., [3, -1]),
    ([(31., 0., 0.), (35., .1, 0.)], 0., [3, 0]),
    ([(31., 0., 2.), (35., 2., 0.)], -1., [0, 0]),
    ([(31., 0., 2.), (35., 2., 0.)], 1., [3, -1]),
])
def test_common_measurement(partition, born, boost, passing):
    jets = [(30., 0., 0.), (10., 2., 0.), (8., -2., 0.)]
    inclusive, yes, no = [partition(jets, sample, born=born, born_boost=boost) for sample in (0, 4, 5)]
    assert yes["classes"] == no["classes"] == inclusive["classes"]
    assert yes["norms"] == no["norms"] == inclusive["norms"]
    assert yes["weights"] == [5, -3, 0, 0, -2, 6, 0, 0, *passing, 0, 0]
    for field in ("weights", "sums"):
        assert [a + b for a, b in zip(yes[field], no[field])] == inclusive[field]
    assert all(a * b == 0 for a, b in zip(yes["weights"], no["weights"]))


@pytest.mark.parametrize("sample,real", [(4, 1), (5, 2)])
def test_no_born_carrier(partition, sample, real):
    jets = [(30., 0., 0.), (10., 2., 0.), (8., -2., 0.)]
    selected = partition(jets, sample, have_empty=False)
    reference = partition(jets, real, have_empty=False)
    for field in ("classes", "weights", "sums", "norms"):
        assert selected[field] == reference[field]


def test_born_requires_light_jet(partition):
    # With only three light flavours, projected row 1 has no Born jet.
    jets = [(30., 0., 0.), (10., 2., 0.), (8., -2., 0.)]
    partition(jets, sample=4, flavours=3, error="at least one light Born jet")
