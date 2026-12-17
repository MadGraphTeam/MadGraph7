"""Probe MG's matching table and its infrared boundary, one colour line at a time.

The output is not the global hardest-emission survival or a PDF-weighted
event Delta. The beam luminosity, other colour lines, and dead zones would
all be needed to construct the latter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[5]
VENDOR = ROOT / "vendor/SudGen"
MODULE = ROOT / "Template/NLO/SubProcesses/montecarlocounter.f"
PROBE = """      module matching_probe
      implicit none
      contains
%s
      end module
      program line_table
      use matching_probe
      implicit none
      double precision masses(21),start,stop,mass,low,hi
      integer ios,pdg,itype
      masses=0d0
      masses(1:5)=[0.33d0,0.33d0,0.5d0,1.5d0,4.8d0]
      do
         read(*,*,iostat=ios) pdg,itype,mass,start,stop
         if(ios.lt.0)exit
         if(ios.gt.0)error stop 1
         hi=pysudakov_safe(start,mass,pdg,itype,masses)
         low=pysudakov_safe(stop,mass,pdg,itype,masses)
         write(*,'(2(es25.17e3,1x))') low,hi
      enddo
      end
"""
COLUMNS = ["pdg", "connection", "mass", "start", "stop", "safe", "at_start", "ratio"]
KINDS = {1: "II", 2: "FF", 4: "FI"}


def source():
    """Extract all three functions as one module, preserving their bodies."""
    text = MODULE.read_text()
    parts = []
    for name in ("pysudakov_safe", "get_to_zero", "emscafun"):
        pos = text.index("function " + name + "(")
        start = text.rindex("\n", 0, pos) + 1
        end = text.index("\n", text.index("end function " + name, pos))
        parts.append(text[start:end])
    return PROBE % "\n".join(parts)


def points():
    for code, kind, mass, start in (
            (2, 1, 91.188, 45.), (21, 1, 125., 62.5),
            (2, 4, 110., 55.), (21, 4, 110., 55.),
            (6, 2, 450., 150.), (6, 4, 450., 150.),
            (4, 1, 91.188, 45.), (5, 1, 91.188, 45.)):
        grid = ({k / 100 for k in range(151)} |
                {1.5 * (start / 1.5) ** (k / 144) for k in range(1, 144)} |
                {0.001, 0.49999, 0.50001, 0.755, 1.00999, 1.01001,
                 2., 3., 5., 7., 10., 15., 20., 30., 40., start})
        for stop in sorted(grid):
            yield code, kind, mass, start, stop


def sample(pc, table=None):
    table = table or VENDOR / "sudakov.f"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.f"
        src.write_text(source())
        exe = src.with_suffix("")
        subprocess.run(["gfortran", "-O1", "-std=legacy", "-ffixed-line-length-132",
                        "-fcheck=all", "-ffpe-trap=invalid,zero,overflow", "-o", exe,
                        src, table, *(VENDOR / f"{dep}.f" for dep in ("dfint", "kerset", "abend"))],
                       cwd=tmp, check=True)
        requests = "".join(" ".join(map(str, row)) + "\n" for row in pc)
        result = subprocess.run([exe], cwd=tmp, input=requests, capture_output=True,
                                text=True, check=True)
        lines = result.stdout.splitlines()
        if len(lines) != len(pc):
            raise ValueError(f"Missing rows from the table evaluator {lines[:3]}")
        for (pdg, kind, mass, start, stop), line in zip(pc, lines):
            low, hi = map(float, line.split())
            if not (math.isfinite(low) and hi > 0 and math.isfinite(hi)):
                raise ValueError(f"Invalid table entry {line}")
            yield pdg, KINDS[kind], mass, start, stop, low, hi, low / hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--table", type=Path, default=VENDOR / "sudakov.f")
    parser.add_argument("--verify-export", type=Path, action="append", default=[])
    args = parser.parse_args()
    grid = args.table.resolve(strict=True)
    digest = hashlib.sha256(grid.read_bytes()).hexdigest()
    for export in args.verify_export:
        if digest != hashlib.sha256((export / "SubProcesses/sudakov.f").read_bytes()).hexdigest():
            parser.error(f"Table mismatch for {export}")
    data = list(sample(list(points()), grid))
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(data)
    print(f"{len(data)} entries, table SHA256 {digest}")


if __name__ == "__main__":
    main()
