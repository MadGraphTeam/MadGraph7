"""Generate a standalone MadLoop output with a given TIRust installation and
param_card overrides (rebuilt 2026-12-09 from campaign.sh of
docs/benchmarkfolder/data/raw/pin6ba/campaign, whose helper of that name was
in a deleted scratchpad).

    gen_out.py LIB MODEL PROCESS OUTDIR [OVERRIDES]

LIB is the lib folder of the TIRust installation ('set tirust LIB --no_save'
before 'generate'), OUTDIR is regenerated. OVERRIDES is a JSON object
{"pdg": mass} of Block MASS entries (e.g. '{"4": 1.5}' for m_c = 1.5 GeV);
a key "DECAY:pdg" sets that width instead. The scripts that evaluate the
output (qp_floor.py, qp_check.py, appendix_b.py, unequal_mass.py) build its
driver themselves.
"""
import json
import os
import sys

sys.path.insert(0, '/shared/external/madloop_onia/madgraph7_madloop_onia/tools')
import onia_loop_check as olc  # noqa: E402


def main(lib, model, process, outdir, overrides=None):
    out = olc.output_process(model, process, os.path.abspath(outdir),
                             extra=['set tirust %s --no_save' % lib], regenerate=True)
    over = json.loads(overrides) if overrides else {}
    masses = dict((int(k), float(v)) for k, v in over.items() if not k.startswith('DECAY:'))
    widths = dict((int(k.split(':')[1]), float(v)) for k, v in over.items() if k.startswith('DECAY:'))
    if masses:
        olc.set_masses(out, masses)
    if widths:
        olc.set_widths(out, widths)
    print('generated %s: %s (%s) in %s, masses %s, widths %s' % (
        os.path.basename(olc.subprocess_dir(out)), process, model, out, masses, widths), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
