"""Reference of the MC masses of MadFKS, for the MC masses of the events of
madspace (MCatNLOMassShell) in test_mcatnlo_mass_shell.py.

For every setup below, this script runs MC@NLO with event generation on an
aMC@NLO output of MadGraph7 (the outputs of make_fks_integrand_reference.py)
without the shower, with add_write_info.f patched by fks_mass_shell_dump.f:
the first DUMP events of every job write what put_on_MC_mshell takes and
gives (see fks_mass_shell_dump.f). They are collected into
madspace/tests/test_data/mcatnlo_mass_shell/<name>.json:

    process, output, shower, mg_commit, the beam energies and, per event,
    H (1 for an H event), i_fks, j_fks (from 1), pdgs, xmi, xmj, xm1, xm2,
    emsum, ecm (of the check against emsum), emass and xmcmass_in (the
    masses of the generation and of put_on_MC_mshell), pp and p_born (the
    event and the Born of MadGraph), and where the generation ran shat,
    ybst_til_tolab, ybst_til_tocm and p_in (the regenerated momenta), then
    mfail, xmcmass (the masses written) and p_out (the momenta after
    put_on_MC_mshell_Hev and put_on_MC_mshell_in), all in the c.m. frame of
    the Born.

The patch is undone after each run. Run from anywhere with a gfortran in
the PATH:

    python madspace/tests/mcatnlo_reference/make_mcatnlo_mass_reference.py
        --keep DIR [--only NAME] [--events N] [--dump N]
"""

import argparse
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fks_reference"))
import make_fks_integrand_reference as mfir  # noqa: E402
import make_mcatnlo_cross_section_reference as mcsr  # noqa: E402
import make_mcatnlo_reference as mmr  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "test_data", "mcatnlo_mass_shell")
# name -> (output, shower): final-state emitters with q > q g and g > q q~
# (epem_jj, epem_jjj), incoming ones (pp_epem), a massive emitter (pp_ttx)
SETUPS = {
    "epem_jj_pythia8": ("epem_jj", "pythia8"),
    "epem_jjj_pythia8": ("epem_jjj", "pythia8"),
    "pp_epem_pythia8": ("pp_epem", "pythia8"),
    "pp_epem_herwig7": ("pp_epem", "herwig7"),
    "pp_ttx_pythia8": ("pp_ttx", "pythia8"),
}
EVENTS = 400
DUMP = 50
ACCURACY = 1e-2
SOURCE = "add_write_info.f"
HOOKS = [
    (
        "         tmpecm=sqrt(2d0*tmpecm)\n",
        "         call mshell_dump_mg(Hevents,i_fks,j_fks,nexternal\n"
        "     $        ,jpart(1,1:nexternal),xmi,xmj,xm1,xm2,emsum,tmpecm\n"
        "     $        ,emass,xmcmass,pp,p_born)\n",
        False,
    ),
    (
        "c special treament here for i_fks and j_fks masses\n",
        "            call mshell_dump_in(nexternal,p)\n",
        True,
    ),
    (
        "            call put_on_MC_mshell_in(p1_cnt(0,1,0),xm1,xm2,mfail)\n",
        "            call mshell_dump_in(nexternal,p1_cnt(0,1,0))\n",
        True,
    ),
    (
        " 888     continue\n",
        "         call mshell_dump_out(Hevents,nexternal,mfail,xmcmass,p\n"
        "     $        ,p1_cnt(0,1,0))\n",
        False,
    ),
]


def patch(out):
    """Puts the hooks into add_write_info.f of the output and removes its
    MC@NLO executables, so that a failed compilation stops the run."""
    sub = os.path.join(out, "SubProcesses")
    path = os.path.join(sub, SOURCE)
    source = mmr.unpatched(path)
    for anchor, text, before in HOOKS:
        source = mmr.insert(source, anchor, text, before=before)
    with open(os.path.join(HERE, "fks_mass_shell_dump.f")) as f:
        source = source.rstrip("\n") + "\n\n" + f.read()
    with open(path, "w") as f:
        f.write(source)
    for stale in glob.glob(os.path.join(sub, "P*", "madevent_mintMC")):
        os.remove(stale)


def unpatch(out):
    path = os.path.join(out, "SubProcesses", SOURCE)
    shutil.copyfile(path + ".orig", path)
    for stale in glob.glob(os.path.join(out, "SubProcesses", "P*", "madevent_mintMC")):
        os.remove(stale)


def numbers(fields):
    return [float(v) for v in fields]


def parse(text):
    """The events of a dump, see the module."""
    events, event = [], None
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        tag, rest = fields[0], fields[1:]
        if tag == "MSBEGIN":
            h, i_fks, j_fks, n = (int(v) for v in rest)
            event = dict(
                H=h, i_fks=i_fks, j_fks=j_fks, pp=[], p_born=[], p_in=[], p_out=[]
            )
        elif tag == "MSPDG":
            event["pdgs"] = [int(v) for v in rest]
        elif tag == "MSMASS":
            values = numbers(rest)
            n = len(event["pdgs"])
            for k, name in enumerate(("xmi", "xmj", "xm1", "xm2", "emsum", "ecm")):
                event[name] = values[k]
            event["emass"] = values[6 : 6 + n]
            event["xmcmass_in"] = values[6 + n : 6 + 2 * n]
        elif tag == "MSPP":
            event["pp"].append(numbers(rest))
        elif tag == "MSPB":
            event["p_born"].append(numbers(rest))
        elif tag == "MSIN":
            event["shat"], event["ybst_til_tolab"], event["ybst_til_tocm"] = numbers(
                rest
            )
        elif tag == "MSP":
            event["p_in"].append(numbers(rest))
        elif tag == "MSOUT":
            event["mfail"] = int(rest[0])
            event["xmcmass"] = numbers(rest[1:])
        elif tag == "MSQ":
            event["p_out"].append(numbers(rest))
        elif tag == "MSEND":
            events.append(event)
            event = None
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", required=True, help="directory of the outputs")
    parser.add_argument("--only", help="only this setup")
    parser.add_argument("--events", type=int, default=EVENTS, help="events per run")
    parser.add_argument("--dump", type=int, default=DUMP, help="events per job")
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
        tag = f"{name}_mass"
        sub = os.path.join(out, "SubProcesses")
        for old in glob.glob(os.path.join(sub, "P*", "*", "mass_shell_dump.txt")):
            os.remove(old)
        shutil.rmtree(os.path.join(out, "Events", f"{tag}_mcatnlo"), ignore_errors=True)
        patch(out)
        # the launch leaves its settings in the run card of the output
        card = os.path.join(out, "Cards", "run_card.dat")
        with open(card) as f:
            old_card = f.read()
        os.environ["MADFKS_MASS_DUMP"] = str(args.dump)
        try:
            mcsr.RUN_CARD["nevents"] = args.events
            mcsr.launch(out, values, shower, ACCURACY, work, tag)
        finally:
            os.environ.pop("MADFKS_MASS_DUMP", None)
            unpatch(out)
            with open(card, "w") as f:
                f.write(old_card)
        events = []
        dumps = sorted(glob.glob(os.path.join(sub, "P*", "*", "mass_shell_dump.txt")))
        for path in dumps:
            with open(path) as f:
                for event in parse(f.read()):
                    event["subprocess"] = os.path.relpath(path, sub).split(os.sep)[0]
                    events.append(event)
        if not events:
            raise RuntimeError(f"{name} wrote no dump")
        run_card, param_card = mfir.read_cards(out)
        data = dict(
            process=process,
            output=output,
            shower=shower,
            mg_commit=commit,
            ebeam=[float(run_card["ebeam1"]), float(run_card["ebeam2"])],
            mc_masses=mmr.mc_masses(sub, mcsr.SHOWERS[shower]),
            param_masses=param_card["mass"],
            events=events,
        )
        path = os.path.join(OUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"{name}: {len(events)} events from {len(dumps)} jobs -> {path}")


if __name__ == "__main__":
    main()
