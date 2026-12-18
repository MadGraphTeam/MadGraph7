"""Regression for finite-pT, high-boost inverse histories in hadron clustering."""
import math
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    if not shutil.which("gfortran"):
        pytest.skip("needs gfortran")
    work = tmp_path_factory.mktemp("boosted_cluster")
    source = Path(__file__).resolve().parents[4] / "Template/NLO/SubProcesses/cluster.f"
    text = source.read_text()
    start = text.index("      double precision function dj_clus(")
    stop = text.index("\n      end\n", text.index("      double precision function DJB_clus(", start))
    (work / "pair.f").write_text(text[start:stop] + "\n      end\n")
    (work / "run.inc").write_text("      integer,parameter::lpp(2)=[1,1]\n")
    (work / "cuts.inc").write_text("      integer,parameter::maxjetflavor=4\n")
    (work / "check.f90").write_text("""
program check
  implicit none
  double precision D, dj_clus, p(0:4), r(0:4)
  external dj_clus
  common/to_dj/D
  D=1d0
  read(*,*) p,r
  write(*,'(es26.17)') dj_clus(p,r)
end program
""")
    subprocess.run(["gfortran", "-O", "-ffixed-line-length-132", "-ffpe-trap=zero,invalid,overflow",
                    "check.f90", "pair.f", "-o", "check"], cwd=work, check=True)

    def query(p, r):
        return float(subprocess.check_output(["./check"], cwd=work,
                     input=" ".join(map(str, p + r)) + "\n", text=True))
    return query


# Reproduced from a native inverse projection in the massive b-pair test.
# Finite pT of the second leg is lost in |p| rounded to double precision.
P = (707831.59673967096, 0.31384879371505237, -1.3272632628010301, 707831.59672275302, 4.7)
R = (389761.97207986523, -0.0027436413891860773, 0.0021330517159962037, 389761.97205152741, 4.7)


@pytest.mark.parametrize("s1,s2", [(1, 1), (-1, -1), (1, -1), (-1, 1)])
def test_forward_pair(cluster, s1, s2):
    p = P[:3] + (s1 * P[3], P[4])
    r = R[:3] + (s2 * R[3], R[4])
    pt = math.hypot(*p[1:3])
    rt = math.hypot(*r[1:3])
    assert math.hypot(rt, r[3]) == abs(r[3]) and rt > 0
    deta = math.asinh(p[3] / pt) - math.asinh(r[3] / rt)
    dphi = math.atan2(p[2], p[1]) - math.atan2(r[2], r[1])
    ref = 4.7**2 + 2 * min(pt, rt)**2 * (math.cosh(deta) - math.cos(dphi))
    assert ref > 4.7**2
    for pair in [(p, r), (r, p)]:
        assert cluster(*pair) == pytest.approx(ref, rel=2e-14)


def test_nonsingular_and_zero_pt(cluster):
    assert cluster((4., 4., 0., 0., 0.), (2., -2., 0., 0., 0.)) == 16.
    assert cluster(P, (4., 0., 0., 4., 0.)) == 0.
