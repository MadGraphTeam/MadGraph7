"""Reference events of MG5aMC at MC@NLO, for the comparison with the events of
madspace (MCatNLORun with events) in test_mcatnlo_events.py.

For every setup below, this script runs MC@NLO with event generation on an
aMC@NLO output of MadGraph7 (the outputs of make_fks_integrand_reference.py)
without the shower, as make_mcatnlo_cross_section_reference.py does for the
cross sections (the virtual at every point, the run card of the process),
with EVENTS events, and collects into
madspace/tests/test_data/mcatnlo_events/<name>.json:

    process, output, shower, mcatnlo_delta, mg_commit, accuracy, events,
    run_card (as the cross-section references), fks_params, param_card, n_f,
    n_l, the cross section of the events (sigma, error) and the ABS cross
    section (abs) of their <init> block, and the histograms of
    mcatnlo_events_testing.py:
    those of the events and, for Pythia8, after a shower of Pythia8
    (pythia8mc) those of SHOWER_EVENTS showered events. Herwig7 is not
    there, so the events of Herwig7 have the histograms of the events only.
    The setups *_delta are MC@NLO-Delta (mcatnlo_delta, Pythia8 only), whose
    events carry the starting scales of their dipoles.

Run from anywhere with a gfortran in the PATH and pythia8mc installed:

    python madspace/tests/mcatnlo_reference/make_mcatnlo_event_reference.py
        --keep DIR [--only NAME] [--events N] [--reuse]
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fks_reference"))
import make_fks_integrand_reference as mfir  # noqa: E402
import make_mcatnlo_cross_section_reference as mcsr  # noqa: E402
import make_mcatnlo_reference as mmr  # noqa: E402
import mcatnlo_events_testing as met  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "test_data", "mcatnlo_events")
# name -> (output, shower, MC@NLO-Delta)
SETUPS = {
    "epem_jj_pythia8": ("epem_jj", "pythia8", False),
    "epem_jj_herwig7": ("epem_jj", "herwig7", False),
    "pp_epem_pythia8": ("pp_epem", "pythia8", False),
    "pp_epem_herwig7": ("pp_epem", "herwig7", False),
    "epem_jj_pythia8_delta": ("epem_jj", "pythia8", True),
    "pp_epem_pythia8_delta": ("pp_epem", "pythia8", True),
}
EVENTS = 20000
SHOWER_EVENTS = 20000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", required=True, help="directory of the outputs")
    parser.add_argument("--only", help="only this setup")
    parser.add_argument("--events", type=int, default=EVENTS, help="events per run")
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
        output, shower, delta = SETUPS[name]
        process, values = mfir.PROCESSES[output]
        if delta:
            values = {**values, "mcatnlo_delta": "True"}
        out = mfir.generate(
            output, process, work, os.path.join(work, f"{output}_gen.log")
        )
        mfir.sum_helicities(out)
        accuracy = mcsr.ACCURACIES.get(name.replace("_delta", ""), mcsr.ACCURACY)
        # launch names the run <tag>_mcatnlo
        tag = f"{name}_events"
        run = os.path.join(out, "Events", f"{tag}_mcatnlo")
        events = glob.glob(os.path.join(run, "events.lhe*"))
        if not (args.reuse and events):
            card = os.path.join(out, "Cards", "FKS_params.dat")
            old = mcsr.set_fks_params(card, mcsr.FKS_PARAMS)
            try:
                mcsr.RUN_CARD["nevents"] = args.events
                run = mcsr.launch(out, values, shower, accuracy, work, tag)
            finally:
                with open(card, "w") as f:
                    f.write(old)
            events = glob.glob(os.path.join(run, "events.lhe*"))
        path = sorted(events)[0]
        sigma, error, absolute = met.init_block(path)
        histograms = met.event_histograms(
            output,
            path,
            shower=shower == "pythia8",
            shower_count=SHOWER_EVENTS,
            delta=delta,
        )
        run_card, param_card = mfir.read_cards(out)
        run_card.update(mmr.read_run_card(out, os.path.basename(run)))
        data = dict(
            process=process,
            output=output,
            shower=shower,
            mcatnlo_delta=delta,
            mg_commit=commit,
            accuracy=accuracy,
            events=histograms["count"],
            run_card=run_card,
            fks_params={
                k: float(v.replace("d", "e")) for k, v in mcsr.FKS_PARAMS.items()
            },
            param_card=param_card,
            **mfir.light_flavors(out),
            sigma=sigma,
            error=error,
            abs=absolute,
            histograms=histograms,
        )
        path = os.path.join(OUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        print(
            f"{path}: {histograms['count']} events, {sigma} +- {error}, ABS {absolute}"
        )


if __name__ == "__main__":
    main()
