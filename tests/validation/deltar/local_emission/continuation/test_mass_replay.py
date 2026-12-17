"""Post-conversion ISR uses both light-cone components of a massive beam."""
from decimal import Decimal
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mass_replay


@pytest.mark.skipif(not shutil.which("gfortran"), reason="need a Fortran compiler")
def test_massive_beam_under_longitudinal_boost(tmp_path):
    # A ggH real emission after the mass adjustment. The incoming quark can be nearly lightlike in a highly boosted frame.
    legs = [("1858.2441167624202", "0", "0", "1858.2440874605927"),
            ("844.23900757516697", "0", "0", "-844.23900757516708"),
            ("1853.5904604162497", "8.7814778691704642", "-9.367789940741861",
             "1853.5459574052911")]
    a, b, i = [[Decimal(x) for x in leg] for leg in legs]

    def dot(x, y):
        return x[0]*y[0]-sum(q*r for q, r in zip(x[1:], y[1:]))

    total = [x+y for x, y in zip(a, b)]
    truth = float((4*dot(total, i)*dot(a, i)/dot(total, total)).sqrt())
    assert truth == pytest.approx(12.8487916677)
    # Dropping the small light-cone component changes the scale measurably.
    assert abs(truth-12.8403343459) > 0.008
    src = """      program replay
      implicit none
      logical,parameter :: Hevents=.true.
      integer,parameter :: orig_i=4
      integer orig_j,l
      double precision p(0:3,4),qafter
      do
         read(*,*,end=99) orig_j,(p(l,1),l=0,3),(p(l,2),l=0,3),(p(l,4),l=0,3)
         qafter=-1d0
""" + mass_replay.POST_ISR + """
         print *,qafter
      enddo
 99   continue
      end
"""
    (tmp_path/"probe.f").write_text(src)
    subprocess.run(["gfortran", "-ffixed-line-length-132", "-fcheck=all",
                    "probe.f", "-o", "probe"], cwd=tmp_path, check=True)
    rows = []
    for d in map(Decimal, ("1", "20", "0.05")):
        def boost(p):
            u, v = d*(p[0]+p[3]), (p[0]-p[3])/d
            return [(u+v)/2, p[1], p[2], (u-v)/2]
        for beam in (1, 2, 3):
            legs = [b, a, i] if beam == 2 else [a, b, i]
            rows.append(" ".join([str(beam)]+[str(x) for p in legs for x in boost(p)]))
    result = subprocess.check_output(["./probe"], cwd=tmp_path, input="\n".join(rows)+"\n", text=True)
    assert list(map(float, result.split())) == pytest.approx([truth, truth, -1.]*3, rel=1.e-7)
