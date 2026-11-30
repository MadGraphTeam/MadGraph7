"""Reference cross sections of MG5aMC at MC@NLO, the cross section and the
ABS cross section of the grid setup of an MC@NLO run, for those of the MC@NLO
integrand of madspace (MCatNLORun of madgraph/mg7/nlo/mcatnlo.py).

For every setup below, this script runs an MC@NLO integration of an aMC@NLO
output of MadGraph7 (the outputs of make_fks_integrand_reference.py, one per
process, generated here where they are missing) without the shower, with
parton_shower the shower of the setup, the accuracy of ACCURACY on the ABS
cross section and the virtual at every point (VirtualFraction and
MinVirtualFraction 1 in FKS_params.dat), since with the virtual trick the ABS
cross section depends on the fraction of the points with the virtual. It
collects into madspace/tests/test_data/mcatnlo_cross_section/<name>.json:

    process, output (the name of the output), shower, mg_commit, accuracy,
    run_card (the values of RUN_CARD, those of the setup, and those the
    integrand depends on, from the banner of the run), fks_params (those of the
    run), param_card, n_f, n_l, the cross section (sigma, error) and the ABS
    cross section (abs, abs_error) in pb, and per subprocess (the P*
    directory) the sums of its channels with their errors added in
    quadrature, from res_1.txt of the run (the grid setup).

The cross section is that of the run at fixed order, the ABS cross section
depends on the shower through the MC counterterms.

Run from anywhere with a gfortran in the PATH:

    python madspace/tests/mcatnlo_reference/make_mcatnlo_cross_section_reference.py
        --keep DIR [--only NAME] [--accuracy ACC] [--reuse]

FKS_params.dat of the output is restored after the run.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fks_reference"))
import make_fks_integrand_reference as mfir  # noqa: E402
import make_mcatnlo_reference as mmr  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "test_data", "mcatnlo_cross_section")
SHOWERS = {"pythia8": "PYTHIA8", "herwig7": "HERWIG7"}
# name -> (output of make_fks_integrand_reference.py, shower). MadFKS cannot
# run Herwig7 with a massive outgoing emitter (pp_ttx).
SETUPS = {
    "epem_jj_pythia8": ("epem_jj", "pythia8"),
    "epem_jj_herwig7": ("epem_jj", "herwig7"),
    "pp_epem_pythia8": ("pp_epem", "pythia8"),
    "pp_epem_herwig7": ("pp_epem", "herwig7"),
    "epem_jjj_pythia8": ("epem_jjj", "pythia8"),
    "epem_jjj_herwig7": ("epem_jjj", "herwig7"),
    "pp_ttx_pythia8": ("pp_ttx", "pythia8"),
}
ACCURACY = 1e-3
ACCURACIES = {
    "pp_ttx_pythia8": 3e-3,
    "epem_jjj_pythia8": 2e-3,
    "epem_jjj_herwig7": 2e-3,
}
# the run card of every run besides the values of the process: a few events
# after the grid setup, no reweighting
RUN_CARD = {
    "nevents": 100,
    "iseed": 4711,
    "reweight_scale": False,
    "reweight_PDF": False,
}
# the virtual at every point
FKS_PARAMS = {"VirtualFraction": "1.0d0", "MinVirtualFraction": "1.0d0"}


def set_fks_params(path, values):
    """Sets values (name -> text) in FKS_params.dat at path, whose lines are
    a #name followed by its value, and returns the old text."""
    with open(path) as f:
        text = f.read()
    lines = text.splitlines()
    for k, line in enumerate(lines[:-1]):
        name = line.strip().lstrip("#")
        if line.strip().startswith("#") and name in values:
            lines[k + 1] = values[name]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return text


def launch(out, values, shower, accuracy, work, name):
    run_name = f"{name}_mcatnlo"
    script = os.path.join(work, f"{run_name}_launch.mg")
    log = os.path.join(work, f"{run_name}_launch.log")
    mfir.mfr.release_lock(out)
    with open(script, "w") as f:
        f.write(f"launch {out} -n {run_name}\n")
        f.write("fixed_order=OFF\norder=NLO\nshower=OFF\ndone\n")
        settings = {
            **RUN_CARD,
            **values,
            "parton_shower": SHOWERS[shower],
            "req_acc": accuracy,
        }
        for key, value in settings.items():
            f.write(f"set {key} {value}\n")
        f.write("done\n")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("MADFKS_INTEGRAND_DUMP", "MADFKS_MCATNLO_DUMP")
    }
    mfir.mfr.madgraph(script, work, log, env=env)
    return os.path.join(out, "Events", run_name)


def parse_results(run):
    """The cross section and the ABS cross section, in total and per
    subprocess, from res_1.txt of the run directory, the result of the grid
    setup (the res_2.txt of the event generation leaves out the channels
    without events, and so does summary.txt)."""
    path = os.path.join(run, "res_1.txt")
    if not os.path.exists(path):
        raise ValueError(f"no res_1.txt in {run}")
    with open(path) as f:
        text = f.read()

    def channels(title):
        block = text.split(title)[1]
        subprocesses = {}
        for line in block.splitlines()[1:]:
            fields = line.split()
            if not fields:
                continue
            if not fields[0].startswith("P"):
                break
            value, error = float(fields[2]), float(fields[3])
            entry = subprocesses.setdefault(fields[0], [0.0, 0.0])
            entry[0] += value
            entry[1] += error**2
        return subprocesses

    signed = channels("Cross section per integration channel:")
    absolute = channels("ABS cross section per integration channel:")
    data = dict(
        sigma=sum(v for v, _ in signed.values()),
        error=sum(e for _, e in signed.values()) ** 0.5,
        abs=sum(v for v, _ in absolute.values()),
        abs_error=sum(e for _, e in absolute.values()) ** 0.5,
        subprocesses={
            name: dict(
                sigma=value,
                error=error**0.5,
                abs=absolute[name][0],
                abs_error=absolute[name][1] ** 0.5,
            )
            for name, (value, error) in signed.items()
        },
    )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", required=True, help="directory of the outputs")
    parser.add_argument("--only", help="only this setup")
    parser.add_argument("--accuracy", type=float, help="req_acc of every run")
    parser.add_argument(
        "--reuse", action="store_true", help="collect the runs already there"
    )
    args = parser.parse_args()

    commit = mfir.mfr.commit(mfir.MG_ROOT)
    os.makedirs(OUT_DIR, exist_ok=True)
    work = args.keep
    os.makedirs(work, exist_ok=True)
    names = [args.only] if args.only else list(SETUPS)
    for name in names:
        output, shower = SETUPS[name]
        process, values = mfir.PROCESSES[output]
        out = mfir.generate(
            output, process, work, os.path.join(work, f"{output}_gen.log")
        )
        mfir.sum_helicities(out)
        accuracy = args.accuracy or ACCURACIES.get(name, ACCURACY)
        run = os.path.join(out, "Events", f"{name}_mcatnlo")
        if not (args.reuse and os.path.exists(os.path.join(run, "res_1.txt"))):
            card = os.path.join(out, "Cards", "FKS_params.dat")
            old = set_fks_params(card, FKS_PARAMS)
            try:
                run = launch(out, values, shower, accuracy, work, name)
            finally:
                with open(card, "w") as f:
                    f.write(old)
        results = parse_results(run)
        # the run card of the run, from its banner, since Cards/run_card.dat
        # holds that of the last run on the output
        run_card, param_card = mfir.read_cards(out)
        run_card.update(mmr.read_run_card(out, f"{name}_mcatnlo"))
        data = dict(
            process=process,
            output=output,
            shower=shower,
            mg_commit=commit,
            accuracy=accuracy,
            run_card=run_card,
            fks_params={k: float(v.replace("d", "e")) for k, v in FKS_PARAMS.items()},
            param_card=param_card,
            **mfir.light_flavors(out),
            **results,
        )
        path = os.path.join(OUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        print(f"{path}: {results['sigma']} +- {results['error']}, ABS {results['abs']}")


if __name__ == "__main__":
    main()
