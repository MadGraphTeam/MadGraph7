"""Exercise the integrated soft and pole logarithms with the linked legacy dot."""
import math
from pathlib import Path
import shutil
import signal
import subprocess

import pytest


# A weak jet in a W+2j Born configuration, in the partonic centre-of-mass frame.
BEAM = (101.19163837136914, 0., 0., -101.19163837136914)
JET = (1.5420628856405092e-5, 3.6622479825981941e-7,
       -1.2337783516814125e-7, -1.5415785793592302e-5)


@pytest.fixture(scope="module")
def evaluate(tmp_path_factory):
    if not shutil.which("gfortran"):
        pytest.skip("needs gfortran")
    work = tmp_path_factory.mktemp("integrated_soft")
    base = Path(__file__).resolve().parents[4] / "Template/NLO"
    fks = (base / "SubProcesses/fks_singular.f").read_text()
    kin = (base / "Source/kin_functions.f").read_text()
    first = fks.index("      double precision function fks_massless_dot(")
    poles = fks.index("      subroutine getpoles(", first)
    lo = kin.index("      double precision function dot(p1,p2)")
    hi = kin.index("\n      end\n", lo) + len("\n      end\n")
    # Use the actual massless pole expression, including the scale in its log.
    massless = fks.index("if(pmass(m).eq.zero.and.pmass(n).eq.zero)then", poles)
    branch = fks[fks.index("\n", massless):fks.index("elseif(", massless)]
    (work / "pair.f").write_text(fks[first:poles] + kin[lo:hi] + """
      subroutine pole(p,m,n,soft_fact)
      implicit none
      include 'q_es.inc'
      integer m,n
      double precision p(0:3,2),soft_fact,kikj,dot,fks_massless_dot
""" + branch + """
      end
""")
    (work / "nexternal.inc").write_text("      integer,parameter::nexternal=2\n")
    (work / "coupl.inc").write_text("")
    (work / "q_es.inc").write_text("      double precision,parameter::qes2=4d0\n")
    (work / "pmass.inc").write_text("      pmass=0d0\n")
    (work / "check.f90").write_text("""
module fks_phase_space_data
  double precision,parameter :: shat=64d0
end module
program check
  implicit none
  double precision p(0:3,2),d,k,ireg,single,dot,fks_massless_dot
  character*4 abrv
  common /to_abrv/ abrv
  abrv='all'
  read(*,*) p
  d=dot(p(:,1),p(:,2))
  k=fks_massless_dot(p(:,1),p(:,2))
  call eikonal_Ireg(p,2,1,0.5d0,ireg)
  call pole(p,2,1,single)
  write(*,'(4es28.17e3)') d,k,ireg,single
end program
""")
    subprocess.run(["gfortran", "-O", "-ffixed-line-length-132", "-fcheck=bounds",
                    "-ffpe-trap=zero,invalid,overflow", "check.f90", "pair.f", "-o", "check"],
                   cwd=work, check=True)

    def query(a, b, invalid=False):
        run = subprocess.run(["./check"], cwd=work, input=" ".join(map(str, a + b)) + "\n",
                             text=True, capture_output=True)
        if invalid:
            # log(0): the weight is not finite and the integrator rejects the point.
            assert run.returncode == -signal.SIGFPE and "eikonal_ireg" in run.stderr
            return
        run.check_returncode()
        return tuple(map(float, run.stdout.split()))
    return query


def check_logs(result, k, r):
    _, recovered, ireg, pole = result
    assert recovered == pytest.approx(k, rel=3e-14, abs=0.)
    assert pole == pytest.approx(math.log(k / 2), abs=2e-13)
    # xi^2 shat / Q_ES^2 = 4. Independent Li_2 series for r <= 1/2.
    s = math.log(4)
    if r == 1:
        ref = s*s/2 - math.pi**2/6
    else:
        assert 0 < r <= 0.5
        li2 = math.fsum(r**n / n**2 for n in range(1, 64))
        t = math.log(r)
        ref = (s + t)**2/2 - li2 - math.log1p(-r)*t
    assert ireg == pytest.approx(ref, rel=2e-14, abs=2e-14)


@pytest.mark.parametrize("factor", [1., 1e-4, 1e-9])
def test_weak_jet(evaluate, factor):
    jet = tuple(x * factor for x in JET)
    # Rationalise E + p_z to avoid the small difference of two energies.
    k = BEAM[0] * (jet[1]**2 + jet[2]**2) / (jet[0] - jet[3])
    for a, b in [(BEAM, jet), (jet, BEAM)]:
        out = evaluate(a, b)
        assert out[0] == 0 and 0 < k < 1e-6
        check_logs(out, k, k / (2 * jet[0] * BEAM[0]))


@pytest.mark.parametrize("energy", [1e-12, 0.999999e-6, 1e-6, 1.000001e-6, 100.])
def test_threshold_and_opposite_limit(evaluate, energy):
    a = (1., 0., 0., 1.)
    for b, r in [((energy, energy, 0., 0.), .5), ((energy, 0., 0., -energy), 1.)]:
        out = evaluate(a, b)
        if 2 * energy * r >= 1e-6:
            assert out[0] == out[1]
        check_logs(out, 2 * energy * r, r)


def test_small_angle(evaluate):
    # Both energies and longitudinal components coincide after rounding.
    out = evaluate((1., 0., 0., 1.), (1., 1e-11, 0., 1.))
    assert out[0] == 0.
    check_logs(out, 5e-23, 2.5e-23)


@pytest.mark.parametrize("b", [(1., 0., 0., 1.), (0., 0., 0., 0.)])
def test_no_artificial_regulator(evaluate, b):
    evaluate((2., 0., 0., 2.), b, invalid=True)
