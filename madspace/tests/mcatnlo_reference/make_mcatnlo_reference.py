"""Reference values of the MC@NLO integrand of MadFKS (sigintF of
driver_mintMC.f), point by point, for the MC counterterms and the S and H
events of madspace.

For every process and shower below, this script generates an aMC@NLO output
with MadGraph7, appends fks_mcatnlo_dump.f to SubProcesses/driver_mintMC.f,
fks_mcatnlo_dump_singular.f to fks_singular.f and fks_mcatnlo_dump_module.f
to the module mc_counterterms of montecarlocounter.f, and calls them at the
anchors of HOOKS. A short MC@NLO run (no shower, a few events) then writes
the first MADFKS_MCATNLO_DUMP points of every channel in its grid setup
(MINT0), and this script collects them into
madspace/tests/test_data/mcatnlo/<name>_<shower>.json:

    process, shower, mg_commit, sources (git hash-object of the MC@NLO
    sources of the template), run_card (the run card of the run),
    param_card (masses and widths of the run), fks_params (FKS_params.dat),
    channels[]:
    subprocess, channel (the GF directory), fks_configurations (the
    fks_configurations.json of the subprocess), mc_masses (the masses of
    the shower by PDG code), shower, mcatnlo_delta, nexternal, fks_configs
    (with the alias sectors of other flavours), fks_integrated (the
    configurations sigintF sums), amp_split_size, qcd_pos, qed_pos, orders (per
    split-order position its orders), born_flows[] (flow, leading, icolup),
    points[] with
        point, ichan, iconfig, ndim, vegas_wgt, xx, rejected (sigintF
        dropped the point), born_flow_weights[] (sum, weights, p_born: the
        weights of the Born colour flows each time get_born_flow_weights
        accepts a Born), flow (the sampled Born colour flow), flow_factor,
        vol, sum, mint (the integrals of the mint function), n1body_wgt,
        ncontr,
        folds[] (index, x, histories[]: the MC subtraction of each FKS
        configuration in the order sigintF evaluates them, with k_fks,
        l_fks, ileg, father, kernel_index, partners, born_flow, gfun_raw,
        connections[] (partner, in_zone (lzone: the splitting is outside
        the dead zone), E0sq, z, xi, xjac, py6pt_weight, damping, xkern,
        xkernazi, xmcxsec), vars (the MC kinematics),
        mc_momenta, p_cm, p_born, born_weights, born_spin_weights,
        in_zones, z, damping, xmcxsec, types and charges (of i_fks, j_fks
        and the mother, the PDG code of j_fks), iden_comp, g, gal (the QED
        coupling), gfun_params (alsf, besf, alazi, beazi, deltaI, deltaO),
        shower_scale(_min, _max),
        nFKSprocess, i_fks, j_fks, xi, y, probne, qMC, sevmc_H, sevmc_S,
        prefactors and subtractions[] (connection, iamp, qcd_power, z,
        xlum_mc_fact, xmcxsec, g22, wgt_S, wgt_H: the weights of the types
        12 and 13)),
        contributions[] (the weight lines: index, type, H_event, nFKS,
        event_nFKS, fold, QCDpower, orderstag, amppos, niproc, wgt, wgts,
        shower_scale, g_strong, y_bst, cpower, bjx, scales2, wgt_ME_tree,
        bias_wgt, momenta, momenta_m, pdg, pdg_uborn, parton_iproc),
        events[] (per FKS configuration and fold the shower scales
        emsca_S_hard, emsca_S, emsca_H and the colours colour_H of the H
        event), icolup_S, icolup_H,
        deltas[] (with MC@NLO-Delta, each compute_delta of the point:
        nFKSprocess, born_flow, special (the flow is special for the
        mother), probne, xbj (the Born momentum fractions), p (the real
        momenta), starting, stopping, masses and dead_zones (of the Born
        dipoles, Born order), h_scales (the starting scales of the H event,
        real order), legs[] (leg, count, partners, sudakov_types, start,
        stop, mass, probability, pdf_stop and pdf_start: the sums of the
        PDFs of the Born flavours at the stopping and starting scales)).

SHOWERS has MC@NLO-Delta with Pythia8 as pythia8_delta, which the runs make
only with --showers, into test_data/mcatnlo_delta/<name>_pythia8_delta.json.

The run of an output keeps everything in its work directory, so --keep DIR
reuses outputs that exist there.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fks_reference"))
import make_fks_reference as mfr  # noqa: E402

MG_ROOT = os.path.realpath(os.path.join(HERE, "..", "..", ".."))
OUT_DIR = os.path.join(HERE, "..", "test_data", "mcatnlo")
# the references of MC@NLO-Delta, for test_mcatnlo_delta.py
DELTA_DIR = os.path.join(HERE, "..", "test_data", "mcatnlo_delta")

HADRONIC = dict(lpp1=1, lpp2=1, ebeam1=6500, ebeam2=6500, pdlabel="nn23nlo")
# name -> (process, run card values)
PROCESSES = {
    # final-state emitters, a colour singlet decaying into a q q~ pair
    "epem_jj": ("e+ e- > u u~ [QCD]", {}),
    # final-state gluon emitters, g > g g and g > q q~ (a small jet radius,
    # since the first points of the grid setup have a nearly collinear Born)
    "epem_jjj": ("e+ e- > u u~ g [QCD]", dict(jetradius=0.01)),
    # initial-state emitters
    "pp_epem": ("p p > e+ e- [QCD]", dict(HADRONIC, mll_sf=30)),
    # massive final-state emitters, gluons connected to two partners
    "pp_ttx": ("p p > t t~ [QCD]", HADRONIC),
}
# name -> (the shower of MadFKS, run card values)
SHOWERS = {
    "pythia8": ("PYTHIA8", {}),
    "herwig7": ("HERWIG7", {}),
    # MC@NLO-Delta, with Pythia8 only
    "pythia8_delta": ("PYTHIA8", dict(mcatnlo_delta=True)),
}
# pairs that MadFKS cannot run
UNSUPPORTED = {
    # the Herwig7 kernel of a massive outgoing emitter calls
    # AP_reduced_massive, which stops ('FIX AP REDUCED MASSIVE')
    ("pp_ttx", "herwig7"),
}
# the showers that the runs make by default, MC@NLO-Delta on request
DEFAULT_SHOWERS = ["pythia8", "herwig7"]
POINTS = 10
# a short run without the shower: the points come from the grid setup
RUN_CARD = {
    "nevents": 100,
    "req_acc": 0.1,
    "iseed": 4711,
    "reweight_scale": False,
    "reweight_PDF": False,
}

# (file, anchor, text inserted after the anchor); every anchor occurs once
HOOKS = [
    (
        "driver_mintMC.f",
        "         call update_vegas_x(xx,x_local)\n",
        "         call fks_mcatnlo_dump_fold(xx,x_local,vegas_wgt,ifl\n"
        "     $        ,ifold_counter)\n",
    ),
    (
        "driver_mintMC.f",
        "         call fill_mint_function_NLOPS(f,n1body_wgt)\n",
        "         call fks_mcatnlo_dump_point(f,n1body_wgt\n"
        "     $        ,point%sample%group_probability\n"
        "     $        ,point%sample%flow_probability,sum)\n",
    ),
    (
        "driver_mintMC.f",
        "      if(ifl.eq.2)call fill_MC_integer(1,point%sample%group,0d0)\n",
        "      if(ifl.eq.2)call fks_mcatnlo_dump_reject\n",
    ),
    (
        "fks_singular.f",
        "         probne=bogus_probne_fun(get_qMC(xi,y))\n      endif\n",
        "      call fks_mcatnlo_dump_probne(xi,y,probne,sevmc_Hev\n"
        "     $     ,sevmc_Sev,get_qMC(xi,y))\n",
    ),
    (
        "fks_singular.f",
        "            call add_wgt(13,orders,-wgt1,0d0,0d0)\n",
        "            call fks_mcatnlo_dump_mcsub(iconnect,iamp,QCD_power\n"
        "     $           ,z(iconnect),xlum_mc_fact\n"
        "     $           ,amp_split_xmcxsec(iamp,iconnect),g22\n"
        "     $           ,sevmc_Sev*f_MC_S*xlum_mc_fact\n"
        "     $           *amp_split_xmcxsec(iamp,iconnect)/g22,-wgt1)\n",
    ),
    (
        "fks_singular.f",
        "      if(sumborn.le.0d0)goto 900\n",
        "      call fks_mcatnlo_dump_flows(flow_weights,max_bcol,sumborn)\n",
    ),
    (
        "montecarlocounter.f",
        "      if (include_gfun) then\n"
        "! The G replacement must vanish smoothly at the shower-scale boundary.\n",
        None,  # the call goes before the anchor, see patch
    ),
]
GFUN_CALL = "      call mc_dump_gfun\n"
DELTA_ANCHOR = "      probne = wgt_sudakov\n"
DELTA_CALL = (
    "      call mc_dump_delta(p,Sevent_starting_scales\n"
    "     $     ,Sevent_stopping_scales,xmasses_nbody,dzones_nbody\n"
    "     $     ,Hevent_starting_scales,leg_connections,idup_s\n"
    "     $     ,idup(1:nexternal-1,1:iproc_born),iproc_born,lpp\n"
    "     $     ,xbjrk_cnt(1:2,0),mcmass,probne)\n"
)
HISTORY_CALL = (
    "      call mc_dump_history(k_fks,l_fks,xi,y,p_cm,p_born,qMC\n"
    "     $     ,kernel_index,n_connect,i_connect,lzone,z\n"
    "     $     ,connection_damping,born_weights,born_spin_weights\n"
    "     $     ,amp_split_xmcxsec)\n"
)
CONNECTION_CALL = (
    "      call mc_dump_connection(i_connect,E0sq,z,xi,xjac,lzone\n"
    "     $     ,PY6PTweight,damping,xkern,xkernazi,amp_split_xmcxsec)\n"
)


def unpatched(path):
    """The source of a kept output without the hooks of an earlier patch:
    every inserted line carries no mark, so the originals are kept as
    path.orig at the first patch."""
    original = path + ".orig"
    if not os.path.exists(original):
        with open(path) as f, open(original, "w") as g:
            g.write(f.read())
    with open(original) as f:
        return f.read()


def insert(source, anchor, text, before=False):
    if source.count(anchor) != 1:
        raise ValueError(f"anchor not found once: {anchor!r}")
    return source.replace(anchor, text + anchor if before else anchor + text)


def patch(out):
    """Puts the hooks into the sources of the output and removes its MC@NLO
    executables, so that a failed compilation stops the run instead of
    running the old ones."""
    sub = os.path.join(out, "SubProcesses")
    sources = {
        name: unpatched(os.path.join(sub, name))
        for name in ("driver_mintMC.f", "fks_singular.f", "montecarlocounter.f")
    }
    for name, anchor, text in HOOKS:
        if text is not None:
            sources[name] = insert(sources[name], anchor, text)
    mc = sources["montecarlocounter.f"]
    mc = insert(mc, HOOKS[-1][1], GFUN_CALL, before=True)
    mc = insert(
        mc, "      end subroutine compute_MCsubtraction_kl\n", HISTORY_CALL, before=True
    )
    mc = insert(
        mc, "      end subroutine xmcsubt_connection\n", CONNECTION_CALL, before=True
    )
    mc = insert(mc, DELTA_ANCHOR, DELTA_CALL)
    with open(os.path.join(HERE, "fks_mcatnlo_dump_module.f")) as f:
        mc = insert(mc, "      end module mc_counterterms\n", f.read(), before=True)
    sources["montecarlocounter.f"] = mc
    for name, appendix in (
        ("driver_mintMC.f", "fks_mcatnlo_dump.f"),
        ("fks_singular.f", "fks_mcatnlo_dump_singular.f"),
    ):
        with open(os.path.join(HERE, appendix)) as f:
            sources[name] = sources[name].rstrip("\n") + "\n\n" + f.read()
    for name, source in sources.items():
        with open(os.path.join(sub, name), "w") as f:
            f.write(source)
    for stale in glob.glob(os.path.join(sub, "P*", "madevent_mintMC")):
        os.remove(stale)


def generate(name, process, work):
    out = os.path.join(work, name)
    if not os.path.isdir(os.path.join(out, "SubProcesses")):
        script = os.path.join(work, f"{name}.mg")
        with open(script, "w") as f:
            f.write("set automatic_html_opening False\n")
            f.write(f"generate {process}\n")
            f.write(f"output {out}\n")
        log = os.path.join(work, f"{name}_mg.log")
        mfr.madgraph(script, work, log, expect=os.path.join(out, "SubProcesses"))
    return out


def card_value(value):
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


def launch(out, shower, values, points, work, tag):
    """A short MC@NLO run of the patched output without the shower, which
    writes the dumps of its grid setup. Returns their paths."""
    sub = os.path.join(out, "SubProcesses")
    for old in glob.glob(os.path.join(sub, "P*", "*", "fks_mcatnlo_dump.txt")):
        os.remove(old)
    mfr.release_lock(out)
    shutil.rmtree(os.path.join(out, "Events", tag), ignore_errors=True)
    script = os.path.join(work, f"{tag}.mg")
    with open(script, "w") as f:
        f.write(f"launch {out} -n {tag}\n")
        f.write("order=NLO\nfixed_order=OFF\nshower=OFF\ndone\n")
        f.write(f"set parton_shower {shower[0]}\n")
        for key, value in {**RUN_CARD, **values, **shower[1]}.items():
            f.write(f"set {key} {card_value(value)}\n")
        f.write("done\n")
    env = dict(os.environ, MADFKS_MCATNLO_DUMP=str(points))
    log = os.path.join(work, f"{tag}.log")
    mfr.madgraph(script, work, log, env=env)
    dumps = sorted(glob.glob(os.path.join(sub, "P*", "*", "fks_mcatnlo_dump.txt")))
    if not dumps:
        with open(log) as f:
            tail = "".join(f.readlines()[-30:])
        raise RuntimeError(f"{tag} wrote no dump, the end of {log}:\n{tail}")
    return dumps


def floats(fields):
    return [float(v) for v in fields]


def ints(fields):
    return [int(v) for v in fields]


def vectors(values):
    return [values[i : i + 4] for i in range(0, len(values), 4)]


def pairs(values):
    return [values[i : i + 2] for i in range(0, len(values), 2)]


def matrix(values):
    n = round(len(values) ** 0.5)
    if n * n != len(values):
        raise ValueError(f"no square matrix: {len(values)} values")
    return [values[i : i + n] for i in range(0, len(values), n)]


MCVARS = (
    "xi y qMC jmass xm12 xm22 xtk xuk xq1q xq2q w1 w2 yij x xij betad betas "
    "kn knbar kn0 shat_n1 gfactsf gfactcl gfactazi"
).split()
MCMOM = ("xp1", "xp2", "xk1", "xk2", "xk3", "pp_rec")
MCPREF = (
    "f_s_MC_S f_s_MC_H f_c_MC_S f_c_MC_H f_sc_MC_S f_sc_MC_H f_MC_S f_MC_H "
    "f_r f_s f_c f_dc f_sc"
).split()


def parse_dump(text):
    """The records of one fks_mcatnlo_dump.txt (see fks_mcatnlo_dump.f) as
    the entries of a channel in the docstring of this script, from shower
    on."""
    data = {"orders": [], "points": []}
    point = fold = None
    connections, gfun_raw, flows = [], None, None
    for line in text.splitlines():
        key, *fields = line.split()
        if key == "SHOWER":
            data.update(
                shower=fields[0],
                mcatnlo_delta=bool(int(fields[1])),
                nexternal=int(fields[2]),
                fks_configs=int(fields[3]),
                fks_integrated=int(fields[4]),
                amp_split_size=int(fields[5]),
            )
        elif key == "ORDERS":
            iamp, qcd_pos, qed_pos, *orders = ints(fields)
            data["orders"].append(dict(iamp=iamp, orders=orders))
            data.update(qcd_pos=qcd_pos, qed_pos=qed_pos)
        elif key == "POINT":
            n, ichan, iconfig, ndim = ints(fields)
            point = dict(
                point=n,
                ichan=ichan,
                iconfig=iconfig,
                ndim=ndim,
                rejected=False,
                folds=[],
                contributions=[],
            )
            flows = []
        elif key == "WEIGHTS":
            point["vegas_wgt"] = float(fields[0])
        elif key == "XX":
            point["xx"] = floats(fields)
        elif key == "FOLD":
            fold = dict(index=int(fields[0]), x=floats(fields[1:]), histories=[])
            point["folds"].append(fold)
            connections, gfun_raw = [], None
        elif key == "MCCONN":
            v = floats(fields[2:])
            connections.append(
                dict(
                    partner=int(fields[0]),
                    in_zone=bool(int(fields[1])),
                    E0sq=v[0],
                    z=v[1],
                    xi=v[2],
                    xjac=v[3],
                    py6pt_weight=v[4],
                    damping=v[5],
                    xkern=v[6:8],
                    xkernazi=v[8:10],
                )
            )
        elif key == "MCCXSEC":
            connections[-1]["xmcxsec"] = floats(fields)
        elif key == "MCGRAW":
            gfun_raw = dict(zip(("gfactsf", "gfactcl", "gfactazi"), floats(fields)))
        elif key == "MCHIST":
            k, l, ileg, father, kernel, n_connect, c1, c2, flow = ints(fields)
            history = dict(
                k_fks=k,
                l_fks=l,
                ileg=ileg,
                father=father,
                kernel_index=kernel,
                n_connect=n_connect,
                partners=[c1, c2][:n_connect],
                born_flow=flow,
                gfun_raw=gfun_raw,
                connections=connections,
                subtractions=[],
            )
            fold["histories"].append(history)
            connections, gfun_raw = [], None
        elif key == "MCVARS":
            history["vars"] = dict(zip(MCVARS, floats(fields)))
        elif key == "MCMOM":
            history["mc_momenta"] = dict(zip(MCMOM, vectors(floats(fields))))
        elif key == "MCP":
            history["p_cm"] = vectors(floats(fields))
        elif key == "MCPB":
            history["p_born"] = vectors(floats(fields))
        elif key == "MCBORN":
            v = floats(fields)
            n = len(v) // 2
            history.update(born_weights=v[:n], born_spin_weights=v[n:])
        elif key == "MCZ":
            v = floats(fields[2:])
            history.update(
                in_zones=[bool(int(c)) for c in fields[:2]], z=v[:2], damping=v[2:4]
            )
        elif key == "MCXSEC":
            v = floats(fields)
            n = len(v) // 2
            history["xmcxsec"] = [v[:n], v[n:]]
        elif key == "MCCOUP":
            v = floats(fields[4:])
            history.update(
                types=dict(zip(("i", "j", "mother", "j_pdg"), ints(fields[:4]))),
                charges=dict(zip(("i", "j", "mother"), v[:3])),
                iden_comp=v[3],
                g=v[4],
                gal=v[5],
            )
        elif key == "MCPARAM":
            history["gfun_params"] = dict(
                zip(
                    ("alsf", "besf", "alazi", "beazi", "deltaI", "deltaO"),
                    floats(fields),
                )
            )
        elif key == "MCSCALES":
            v = floats(fields)
            n = len(v) // 3
            history.update(
                shower_scale=v[:n],
                shower_scale_min=v[n : 2 * n],
                shower_scale_max=v[2 * n :],
            )
        elif key == "MCPROB":
            nfks, i_fks, j_fks = ints(fields[:3])
            v = floats(fields[3:])
            history.update(
                nFKSprocess=nfks,
                i_fks=i_fks,
                j_fks=j_fks,
                xi=v[0],
                y=v[1],
                probne=v[2],
                qMC=v[3],
                sevmc_H=v[4],
                sevmc_S=v[5],
            )
        elif key == "MCPREF":
            v = floats(fields)
            history["prefactors"] = dict(zip(MCPREF, v), f_dsc=v[13:17])
        elif key == "MCSUB":
            c, iamp, qcd_power = ints(fields[:3])
            v = floats(fields[3:])
            history["subtractions"].append(
                dict(
                    connection=c,
                    iamp=iamp,
                    qcd_power=qcd_power,
                    z=v[0],
                    xlum_mc_fact=v[1],
                    xmcxsec=v[2],
                    g22=v[3],
                    wgt_S=v[4],
                    wgt_H=v[5],
                )
            )
        elif key == "FLOW":
            point.update(
                flow=int(fields[0]),
                flow_factor=float(fields[1]),
                vol=float(fields[2]),
                sum=int(fields[3]),
            )
        elif key == "F":
            v = floats(fields)
            point.update(mint=v[:-1], n1body_wgt=v[-1])
        elif key == "NCONTR":
            point["ncontr"] = int(fields[0])
        elif key == "CONTR":
            i, itype, h, nfks, enfks, ifold, qcdpower, tag, amppos, niproc = ints(
                fields
            )
            contribution = dict(
                index=i,
                type=itype,
                H_event=bool(h),
                nFKS=nfks,
                event_nFKS=enfks,
                fold=ifold,
                QCDpower=qcdpower,
                orderstag=tag,
                amppos=amppos,
                niproc=niproc,
            )
            point["contributions"].append(contribution)
        elif key == "W":
            v = floats(fields)
            contribution.update(
                wgt=v[0:3],
                wgts=v[3],
                shower_scale=v[4],
                g_strong=v[5],
                y_bst=v[6],
                cpower=v[7],
                bjx=v[8:10],
                scales2=v[10:13],
                wgt_ME_tree=v[13:15],
                bias_wgt=v[15],
            )
        elif key == "P":
            contribution["momenta"] = vectors(floats(fields))
        elif key == "PM":
            v = vectors(floats(fields))
            contribution["momenta_m"] = [v[: len(v) // 2], v[len(v) // 2 :]]
        elif key == "PDG":
            v = ints(fields)
            contribution.update(pdg=v[: len(v) // 2], pdg_uborn=v[len(v) // 2 :])
        elif key == "LUM":
            contribution["parton_iproc"] = floats(fields)
        elif key in ("EMSCAS", "EMSCAH", "ECOLH"):
            ifks, ifold = ints(fields[:2])
            events = point.setdefault("events", {})
            entry = events.setdefault(f"{ifks} {ifold}", dict(nFKS=ifks, fold=ifold))
            if key == "EMSCAS":
                v = floats(fields[2:])
                entry.update(emsca_S_hard=v[0], emsca_S=matrix(v[1:]))
            elif key == "EMSCAH":
                entry["emsca_H"] = matrix(floats(fields[2:]))
            else:
                entry["colour_H"] = pairs(ints(fields[2:]))
        elif key == "ICOLS":
            point["icolup_S"] = pairs(ints(fields))
        elif key == "ICOLH":
            point["icolup_H"] = pairs(ints(fields))
        elif key == "BFLOW":
            v = ints(fields)
            flows.append(dict(flow=v[0], leading=bool(v[1]), icolup=pairs(v[2:])))
        elif key == "FLOWW":
            v = floats(fields[1:])
            point.setdefault("born_flow_weights", []).append(
                dict(sum=v[0], weights=v[1:])
            )
        elif key == "FLOWP":
            point["born_flow_weights"][-1]["p_born"] = vectors(floats(fields))
        elif key == "DELTA":
            nfks, flow, special = ints(fields[:3])
            v = floats(fields[3:])
            delta = dict(
                nFKSprocess=nfks,
                born_flow=flow,
                special=bool(special),
                probne=v[0],
                xbj=v[1:3],
                legs=[],
            )
            point.setdefault("deltas", []).append(delta)
        elif key == "DP":
            delta["p"] = vectors(floats(fields))
        elif key in ("DSTART", "DSTOP", "DMASS", "DH"):
            name = dict(DSTART="starting", DSTOP="stopping", DMASS="masses")
            delta[name.get(key, "h_scales")] = matrix(floats(fields))
        elif key == "DZONE":
            delta["dead_zones"] = matrix([bool(v) for v in ints(fields)])
        elif key == "DLEG":
            leg, count, p1, p2, t1, t2 = ints(fields[:6])
            v = floats(fields[6:])
            delta["legs"].append(
                dict(
                    leg=leg,
                    count=count,
                    partners=[p1, p2][:count],
                    sudakov_types=[t1, t2][:count],
                    start=v[0:2][:count],
                    stop=v[2:4][:count],
                    mass=v[4:6][:count],
                    probability=v[6],
                    pdf_stop=v[7:9][:count],
                    pdf_start=v[9:11][:count],
                )
            )
        elif key == "REJECTED":
            point["rejected"] = True
        elif key == "END":
            if "events" in point:
                point["events"] = list(point["events"].values())
            if flows:
                if data.setdefault("born_flows", flows) != flows:
                    raise ValueError(f"point {point['point']}: other Born flows")
            data["points"].append(point)
            point = fold = None
        else:
            raise ValueError(f"unknown record {key}")
    if point is not None:
        raise ValueError(f"point {point['point']} has no END")
    return data


def read_run_card(out, tag):
    """The values of the run card of the run tag as {name: string}, from its
    banner (MadGraph resets iseed in Cards/run_card.dat after a run)."""
    banner = glob.glob(os.path.join(out, "Events", tag, f"{tag}_*_banner.txt"))
    if len(banner) != 1:
        raise RuntimeError(f"no single banner of {tag}: {banner}")
    with open(banner[0]) as f:
        text = f.read()
    card = re.search(r"<MGRunCard>(.*?)</MGRunCard>", text, re.DOTALL)
    values = {}
    for line in card.group(1).splitlines():
        line = line.split("!")[0].split("#")[0]
        if "=" in line:
            value, name = (s.strip() for s in line.split("=", 1))
            values[name] = value
    return values


def mc_masses(pdir, shower):
    """The masses of the shower in MCmasses_<shower>.inc as {pdg: mass}."""
    masses = {}
    with open(os.path.join(pdir, f"MCmasses_{shower}.inc")) as f:
        for line in f:
            m = re.match(r"\s*mcmass\((\d+)\)\s*=\s*(\S+)", line)
            if m:
                masses[m.group(1)] = float(m.group(2).lower().replace("d", "e"))
    return masses


def fks_params(pdir):
    """The settings of FKS_params.dat of a subprocess as {name: string}
    (the MC@NLO switches FKSExplicitSum, MCSubtractionAtFixedFlow,
    MCExplicitKLSum among them)."""
    values, name = {}, None
    with open(os.path.join(pdir, "FKS_params.dat")) as f:
        for line in f:
            line = line.split("!")[0].strip()
            if line.startswith("#"):
                name = line[1:].strip()
                values[name] = ""
            elif line and name is not None:
                values[name] = (values[name] + " " + line).strip()
    return values


def masses_widths(out):
    card = mfr.param_card(out)
    return dict(
        mass={str(code): v for (block, code), v in card.items() if block == "mass"},
        width={str(code): v for (block, code), v in card.items() if block == "decay"},
    )


def template_sha(names):
    """git hash-object of the MC@NLO sources of the template, which identify
    the Fortran of the data without changing with every commit."""
    return {
        name: subprocess.run(
            ["git", "hash-object", f"Template/NLO/SubProcesses/{name}"],
            cwd=MG_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for name in names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=POINTS, help="points per channel")
    parser.add_argument("--keep", help="keep the generated outputs in this directory")
    parser.add_argument(
        "--only", nargs="*", help="only these processes (names of PROCESSES)"
    )
    parser.add_argument(
        "--showers",
        nargs="*",
        default=DEFAULT_SHOWERS,
        help="these showers (names of SHOWERS)",
    )
    args = parser.parse_args()

    mg_commit = mfr.commit(MG_ROOT)
    sources = template_sha(["driver_mintMC.f", "fks_singular.f", "montecarlocounter.f"])
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(DELTA_DIR, exist_ok=True)
    work = args.keep or tempfile.mkdtemp(prefix="mcatnlo_reference_")
    os.makedirs(work, exist_ok=True)
    for name, (process, values) in PROCESSES.items():
        if args.only and name not in args.only:
            continue
        out = generate(name, process, work)
        patch(out)
        for shower in args.showers:
            tag = f"{name}_{shower}"
            if (name, shower.split("_")[0]) in UNSUPPORTED:
                print(f"{tag}: not supported by MadFKS, skipped")
                continue
            dumps = launch(out, SHOWERS[shower], values, args.points, work, tag)
            data = dict(
                process=process,
                shower=shower,
                mg_commit=mg_commit,
                sources=sources,
                run_card=read_run_card(out, tag),
                param_card=masses_widths(out),
                fks_params=fks_params(os.path.dirname(os.path.dirname(dumps[0]))),
                channels=[],
            )
            for path in dumps:
                pdir, channel = os.path.split(os.path.dirname(path))
                with open(path) as f:
                    dumped = parse_dump(f.read())
                with open(os.path.join(pdir, "fks_configurations.json")) as f:
                    configurations = json.load(f)
                data["channels"].append(
                    dict(
                        subprocess=os.path.basename(pdir),
                        channel=channel,
                        fks_configurations=configurations,
                        mc_masses=mc_masses(pdir, SHOWERS[shower][0]),
                        **dumped,
                    )
                )
            out_dir = DELTA_DIR if shower.endswith("_delta") else OUT_DIR
            path = os.path.join(out_dir, f"{tag}.json")
            with open(path, "w") as f:
                json.dump(data, f, separators=(",", ":"))
                f.write("\n")
            npts = sum(len(c["points"]) for c in data["channels"])
            print(f"{path}: {len(data['channels'])} channels, {npts} points")
    if not args.keep:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
