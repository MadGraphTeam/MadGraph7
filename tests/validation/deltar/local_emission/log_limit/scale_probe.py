#!/usr/bin/env python3
"""Scale the beam and the colour-singlet mass to open a resolved logarithmic interval.

Diagnostic only. No mass or scale change is made in the benchmark exports.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SUD = HERE.parent / "sudakov"
sys.path.insert(0, str(SUD))
import patch_probe
import run_mg


def set_angle_floor(export, power):
    """Change the common ISR chart in a private test export only.

    The production code and the Poisson proposal both take the endpoint
    from fks_radiation_maps. Changing just one invalidates the comparison.
    """
    if power not in (7, 8, 9, 10):
        raise ValueError('unrecognised angular regularization')
    path = export/'SubProcesses/genps_fks_radiation.f'
    if not path.resolve().is_relative_to(export.resolve()):
        raise ValueError('radiation source is not private')
    original = path.read_text()
    value = patch_probe.once(original, 'isr_ctiny=5d-7', f'isr_ctiny=5d-{power}', 'ISR chart')
    if power != 7:
        path.write_text(value)


def launch(root, proc, *, events, seed, level, factor, model, ctiny, isr_cover=False):
    root = root.resolve()
    export = root/"procs"/proc
    if not Path("bin/madgraph").is_file() or export.exists():
        raise ValueError("use the MG root and a new private output")
    if (proc == "higgs") != (model is not None):
        raise ValueError("supply the EFT model for Higgs only")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, "-I", HERE.parent/"generate.py", export, proc, "--prepare-only",
           "--mode", "3", "--folds", "1", "--ordering", "1", "--jobs", "2",
           "--level", str(level), "--seed", str(seed), "--events", str(events)]
    if isr_cover:
        if ctiny != 7:
            raise ValueError("choose one of --ctiny and --isr-cover")
        cmd += ["--isr-cover"]
    if model:
        cmd += ["--model", model]
    subprocess.run(cmd, check=True)
    # The auxiliary survival table must reach the test beam energy.
    # Measure at event-dependent thresholds later using all the raw marks.
    patch_probe.MODULE_DECL = patch_probe.once(patch_probe.MODULE_DECL, "6500.00d0]",
                                              f"{500*factor}.00d0]", "upper endpoint")
    sys.argv = ["patch_probe", str(export)]
    patch_probe.main()
    set_angle_floor(export, ctiny)
    run_mg.COMMON = run_mg.COMMON.replace(" 6500", f" {500*factor}").replace(
        "deltar_running True", "deltar_running False")
    per = ["set run_card folding 1 1 1", "set run_card deltar_ordering 1",
           "set run_card fixed_fac_scale True", "set run_card muf_ref_fixed 100",
           "set run_card fixed_ren_scale True", "set run_card mur_ref_fixed 100"]
    if isr_cover:
        per.append("set run_card deltar_isr_cover True")
    if proc == "dy":
        per.append(f"set run_card mll_sf {100*factor}")
    else:
        per.append(f"set param_card mass 25 {125*factor}")
    run_mg.PER[proc] = per
    root.joinpath("logs").mkdir(exist_ok=True)
    sys.argv = ["run_mg", str(root), proc, "probe", str(events), str(seed)]
    run_mg.main()
    base = root/"data"/(proc+"_probe")
    meta = dict(process=proc, level=level, factor=factor, n=events, seed=seed, muf=100., ctiny=ctiny,
                isr_cover=isr_cover)
    base.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
    subprocess.run([sys.executable, "-I", SUD/"parse_probe.py", base, "2"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("proc", choices=["dy", "higgs"])
    p.add_argument("--events", type=int, default=5000)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--factor", type=int, choices=[50, 100, 200], default=200)
    p.add_argument("--level", type=int, choices=[2, 3, 4], default=3)
    p.add_argument("--ctiny", type=int, choices=[7, 8, 9, 10], default=7,
                   help="use y_min=5*10^(-N) in the private ISR map")
    p.add_argument("--isr-cover", action="store_true", help="use the adaptive ISR endpoint from the run card")
    launch(**vars(p.parse_args()))
