"""A finite-list check of projected-weight recovery at resolved ISR marks."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recover_export as ex

SP = HERE.parents[4]/"Template/NLO/SubProcesses"
DRIVER = """
      program trial
      use deltar_first
      implicit none
      type(ordered_debit) :: state
      integer last(0:2),i,j,n,p,screen
      real(8),allocatable :: q(:,:),k(:,:),t(:,:),w(:,:),h(:,:)
      real(8) weight,raw,cut,el,er,credit,diff,w0,empty(2),debit(2)
      last(0)=0
      do
         read(*,*,end=99) last(1),n,p,screen
         last(2)=n
         allocate(q(2,n),k(2,n),t(2,n),w(2,n),h(2,n))
         do i=1,n
            read(*,*) q(:,i),k(:,i)
         end do
         call state%reset(2,n)
         t=k
         weight=1
         diff=0
         do j=1,p
            read(*,*) cut,raw
            el=survival_above(cut,q(:,:last(1)),k(:,:last(1)),screen)
            er=survival_above(cut,q(:,last(1)+1:),k(:,last(1)+1:),screen)
            call recover_double(state,q,last(1),cut,raw,el,er,credit,diff)
            weight=weight-credit
         end do
         call combine_first(1.d0,weight,last,q,k,t,w,w0,h,empty,debit,diff,screen,ordered=state)
         write(*,*) 1.d0-weight,w0,w
         deallocate(q,k,t,w,h)
      end do
 99   continue
      contains
""" + (HERE/"recover.inc").read_text() + """
      end program
"""


def test_patch_is_isolated_and_checks_integrand(tmp_path):
    f = tmp_path/"SubProcesses/deltar_local.f"
    f.parent.mkdir()
    f.symlink_to(SP/f.name)
    with pytest.raises(ValueError, match="fresh"):
        ex.prepare(tmp_path)
    f.unlink()
    shutil.copy(SP/f.name, f)
    with pytest.raises(ValueError, match="deltar_isr_restore directly"):
        ex.prepare(tmp_path)
    text = f.read_text()
    assert text == (SP/f.name).read_text()
    assert not (tmp_path/"recovery.json").exists()
    assert text.count("call ordered%restore(") == 1
    assert text.count("call split_real(") == text.count("call combine_first(") == 1
    assert text.index("call ordered%restore(") < text.index("base=base-sum(fin)")


def reference(q, k, edge, cuts, raw):
    """Enumerate the two winning events, including no emission and same-scale ties."""
    from itertools import product
    def outcomes(start, end):
        for chosen in product(range(3), repeat=end-start):
            prob, best, loc = 1., -np.inf, -1
            for site, mark in enumerate(chosen, start):
                prob *= (1.-sum(k[site])) if mark == 2 else k[site, mark]
                if mark != 2 and q[site, mark] > best:
                    best, loc = q[site, mark], 2*site+mark
            yield prob, best, loc
    output = np.zeros(q.size+2)
    for pl, tl, left in outcomes(0, edge):
        for pr, tr, right in outcomes(edge, len(q)):
            m = pl*pr
            extra = raw[cuts >= max(tl, tr)].sum()
            output[0] += m*extra
            output[2+left] += .5*m*(1.-extra)
            output[2+right] += .5*m*(1.-extra)
    return output


def test_scale_cumulant_cannot_receive_a_softer_debit():
    """Compute the net change above v by enumeration and by conditional survival."""
    rng = np.random.default_rng(87064)
    for n in range(5):
        for edge in range(n+1):
            q = rng.integers(1, 6, size=(n, 2))
            for factor in (0., .5, 1., 2.):
                k = rng.dirichlet(np.ones(3), size=n)[:, :2]*factor
                def survival(t):
                    terms = 1. - (k*(q > t)).sum(axis=1)
                    return np.array([terms[:edge].prod(), terms[edge:].prod()])
                for t in range(6):
                    c = rng.uniform(.01, 3.)
                    cuts = np.array([t])
                    change = (reference(q, k, edge, cuts, np.array([c]))
                              - reference(q, k, edge, cuts, np.zeros(1)))
                    for v in range(6):
                        actual = change[0]*(t > v) + change[2:][q.ravel() > v].sum()
                        predicted = c*.5*survival(v) @ survival(t)[::-1] if t > v else 0.
                        assert actual == pytest.approx(predicted, abs=1e-13, rel=1e-13)


@pytest.mark.skipif(not shutil.which("gfortran"), reason="gfortran needed")
@pytest.mark.parametrize("production", [True, False], ids=["native", "validation"])
def test_all_winners_and_both_empty_outcomes(tmp_path, production):
    src = tmp_path/"test.f"
    driver = DRIVER
    if production:
        driver = driver.split("      contains", 1)[0] + "      end program\n"
        driver = driver.replace("call recover_double(state,", "call state%restore(")
    src.write_text(driver)
    subprocess.run(["gfortran", "-fcheck=all", "-ffixed-line-length-132",
                    str(SP/"deltar_first.f90"), str(src), "-o", "test"], cwd=tmp_path, check=True)
    cases, expected = [], []
    rng = np.random.default_rng(72)
    for n in range(6):
        for edge in range(n+1):
            for screen in (1, 2):
                for factor in (.25, 1.):
                    q = rng.integers(1, 5, size=(n, 2))
                    k = rng.dirichlet([2., 2., 1.], size=n)[:, :2]*screen*factor
                    if n:
                        k[0] = [1., 0.]
                    cuts, raw = np.arange(5), rng.random(5)*.4
                    cases.append(f"{edge} {n} {len(raw)} {screen}")
                    cases.extend(" ".join(map(str, row)) for row in np.column_stack([q, k]))
                    cases.extend(f"{t} {v}" for t, v in zip(cuts, raw))
                    expected.extend(reference(q, k, edge, cuts, raw))
    out = subprocess.check_output(["./test"], cwd=tmp_path, text=True, input="\n".join(cases)+"\n")
    np.testing.assert_allclose(np.fromstring(out, sep=" "), expected, atol=2.e-14, rtol=2.e-14)
