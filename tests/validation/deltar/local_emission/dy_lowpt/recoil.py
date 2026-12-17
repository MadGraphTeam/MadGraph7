#!/usr/bin/env python3
"""Audit the DY recoil peak as a sum of signed, disjoint event contributions.

The zero bin is exact. The smallest positive double is a convenient lower
edge for the next bin. Every denominator includes *all* generated events.
All entries are integrated pb. No spectrum is normalized to its own area.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from analyse import integration, load_table

LOG = [0.] + [.25*2**(k/3) for k in range(34)]
POS = float(np.nextafter(0., 1.))
DETAIL = sorted(set([0., POS, .1, .2, .25, .3, .4, .45, .5, .55, .6, .7, .8,
                     .85, .9, .95, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5,
                     1.6, 1.7, 1.8, 1.9, 2., 2.1, 2.2, 2.3, 2.5, 2.75, 3.,
                     3.5, 4., 4.5, 5., 5.5, 6., 7., 8., 9., 10., 12., 15.,
                     20., 25., 30., 40., 60., 100., 200.]))
CUM = [POS, .25, .5, .8, 1., 1.25, 1.5, 2., 3., 5., 10., 20., 30., np.inf]
STAGES = ["empty", "soft", "one", "more", "real", "real_isr", "remnant", "remnant_isr"]


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verified_pair(work, tag, variant):
    if variant == "primordial":
        sys.path.insert(0, str(HERE))
        import primordial
        return primordial.checked(work, tag)
    if variant=="mggrid":
        sys.path.insert(0, str(HERE))
        import grid_replay
        return grid_replay.checked(work,tag)
    sys.path.insert(0, str(HERE.parent/"continuation"))
    import response_inputs as ri
    src, old, meta, mode, floor, params, nominal = ri.hf.inputs(work, tag)
    paired = work/"handoff"/f"{tag}_{variant}"
    detail = json.loads(paired.with_suffix(".pair.json").read_text())
    ri.check_headers(nominal, paired.with_suffix(".summary.txt").read_text(), variant)
    required = dict(tag=tag, variant=variant, params=params+ri.hf.coupling_control(variant),
                    driver_hash=sha(work/"build"/"shower_deltar"), lhe_hash=meta["input_sha256"],
                    original=sha(old.with_suffix(".csv")), altered=sha(paired.with_suffix(".csv")))
    if any(detail[k] != v for k,v in required.items()) or detail["targeted"] != detail["n"]:
        raise ValueError(f"unverified paired input {tag}, {variant}")
    return paired


def read(work, tag, variant="nominal"):
    root = work/"runs"/tag
    obs = work/"obs"/tag
    event, = list((root/"Events").glob("*/events.lhe.gz"))
    cfg = json.loads(root.with_name(tag+"_run.json").read_text())
    rep = json.loads(obs.with_suffix(".report.json").read_text())
    summary = obs.with_suffix(".summary.txt").read_text()
    need = ["beams = 2212 2212 6500 6500", "event_seeds = on", "exit_status = 0",
            "event_norm = average", "pythia_version = 8.318"]
    if (cfg["process"] != "dy" or cfg.get("standard",False) or cfg.get("level") is not None
            or not all(x in summary.splitlines() for x in need)
            or not all(x["ok"] for x in rep["checks"])
            or sha(event) != rep["input_sha256"]):
        raise ValueError(f"unverified run or mismatched input {tag}")
    n, mode = cfg["events"], cfg["mode"]
    if mode not in (0,3) or rep["mode3"] != bool(mode) or rep["summary"]["events_ok"].split()[0] != str(n):
        raise ValueError("invalid matching mode or number of events")
    attrs = json.loads((root/"rebase.json").read_text()) if (root/"rebase.json").exists() else {}
    if (root/"beamtest.json").exists():
        beam = json.loads((root/"beamtest.json").read_text())
        if (sha(root/"SubProcesses/deltar_shower.cc") != beam["outadapter"] or
                sha(root.with_name(tag+"_run.mg7")) != beam["outcard"]):
            raise ValueError("changed PDF control inputs")
        attrs["beam"] = beam
    if (root/"ircheck.json").exists():
        trial = json.loads((root/"ircheck.json").read_text())
        if attrs or not trial["final"]:
            raise ValueError("ambiguous diagnostic")
        for fn, digest in trial["final"].items():
            path = root.with_name(fn) if fn==tag+"_run.mg7" else root/"SubProcesses"/fn
            if Path(fn).name!=fn or path.is_symlink() or sha(path)!=digest:
                raise ValueError("changed infrared control inputs")
        attrs["ir"] = trial
    for fn,digest in attrs.get("final",{}).items():
        if sha(root/"SubProcesses"/fn) != digest:
            raise ValueError("changed diagnostic source")
    mint = integration(event.parent)
    h = load_table(obs.with_suffix(".csv"), ["ievt","status","w_lhe","ll_pt","ll_y","ll_m","isorh"])
    if variant != "nominal":
        orig = h
        obs = verified_pair(work, tag, variant)
        h = load_table(obs.with_suffix(".csv"), list(orig))
        if any(not np.array_equal(h[k], orig[k]) for k in ("ievt","status","w_lhe","isorh")):
            raise ValueError("mismatched signed event or class in paired run")
    cfile = obs.with_suffix(".ceiling.csv")
    c = load_table(cfile, ["ievt","status","q","n_isr","n_fsr","t1","kind1","n_viol"])
    cls = np.loadtxt(cfile, dtype="U4", delimiter=",", skiprows=1, usecols=(2,), ndmin=1)
    w = h["w_lhe"]
    if (any(not np.array_equal(x["ievt"],np.arange(n)) or x["status"].any() for x in (c,h))
            or not np.all(np.abs(w)==abs(w[0])) or not np.isclose(abs(w[0]),mint["J"],rtol=1.e-6)
            or not np.isfinite([w,h["ll_pt"],h["ll_y"],h["ll_m"]]).all()
            or np.any(h["ll_pt"]<0)):
        raise ValueError(f"invalid signed sample {tag}")
    expected = {"S0","W","F"} if mode==3 else {"S","H"}
    if not set(cls) <= expected or not np.array_equal(h["isorh"]==1,np.isin(cls,["S","S0"])):
        raise ValueError("bad class identity")
    if mode==3 and c["n_viol"].any():
        raise ValueError("continuation crossed a ceiling")
    source = dict(lhe=rep["input_sha256"], obs=sha(obs.with_suffix(".csv")), shower=sha(cfile),
                  local=sha(root/"SubProcesses/deltar_local.f"), first=sha(root/"SubProcesses/deltar_first.f90"))
    info = dict(tag=tag, variant=variant, source=source, seed=int(rep["summary"]["seed"]), J=abs(w[0]), rel=mint['dJ']/mint['J'],
                n=n, negative=int((w<0).sum()), signed=float(w.mean()), mint=mint, cfg=cfg, probe=attrs)
    return info, h, c, cls


def classify(pt, cls, shower, floor=1., *, primordial=False):
    """S order is the Pythia first t. W order is the generated MG scale.

    S0 records can radiate below their floor. The soft group includes all
    such emissions. A resolved S history in the reference has first t>=floor.
    For low-recoil DY all primary emissions on a Born state are ISR.
    An empty Born shower can recoil from the primordial kick alone.
    """
    nISR = shower["n_isr"]
    born = np.isin(cls, ["S0","S"])
    expected_zero = np.zeros(len(pt), dtype=bool) if primordial else born & (nISR==0)
    if not np.array_equal(expected_zero, pt==0):
        raise ValueError("unexpected source of a zero-recoil event")
    if np.any(born & (nISR>0) & ((shower["kind1"]!=1) | ~np.isfinite(shower["t1"]))):
        raise ValueError("expected ISR as first shower step")
    g = np.full(len(pt), -1, dtype=int)
    g[born & (nISR==0)] = 0
    g[born & (nISR>0) & ((shower["t1"]<floor) | (cls=="S0"))] = 1
    g[(cls=="S") & (shower["t1"]>=floor) & (nISR>0)] = 2
    g[cls=="W"] = 2
    g[(g==2) & (nISR>(cls=="S").astype(int))] = 3
    g[cls=="H"] = 4
    g[cls=="F"] = 6
    g[(g>=4) & (nISR>0)] += 1
    if (g<0).any():
        raise ValueError("lost records")
    return g


def hist(pt, weights, group, edges, nsource, keep, rel, cumul=False):
    """Sufficient statistics for constant-magnitude signed weights.

    Fixed-N covariance of mean bin cross sections is
    (diag(E[X²])-outer(mean,mean))/(N-1)+rel² outer(mean,mean) for
    mutually exclusive bins. For cumulative bins use the intersection
    in place of the diagonal. Only standard errors are printed here.
    """
    n = len(weights)
    if n<=1 or not np.all(abs(weights)==abs(weights[0])):
        raise ValueError("unweighted input required")
    ids = np.searchsorted(edges,pt[keep],side="right")-int(not cumul)
    k = len(edges)+int(cumul)
    idx = ids*nsource + group[keep]
    def count(sel):
        a = np.bincount(idx[sel],minlength=k*nsource).reshape(k,nsource)
        if cumul:
            a = np.cumsum(a,axis=0)[:-1]
        return np.column_stack([a,a.sum(axis=1)])
    size = count(slice(None))
    neg = count(weights[keep]<0)
    J = abs(weights[0])
    pb = (size-2*neg)*(J/n)
    err = np.sqrt(np.maximum(0.,(size*(J**2/n)-pb**2)/(n-1))+(rel*pb)**2)
    return size,neg,pb,err


def results(info, h, c, cls):
    tag = info["tag"]
    pt = h["ll_pt"]
    ay = np.abs(h["ll_y"])
    group = classify(pt,cls,c,info["cfg"].get("cut",1.),
                     primordial=info.get("variant") == "primordial")
    slices = {"all":np.ones(len(pt),bool), "central":ay<.5, "forward":ay>=3.5}
    slices.update({str(x):(ay>=x)&(ay<(x+.5)) for x in np.arange(0.,3.5,.5)})
    for view,edges in (("log",LOG),("cumul",CUM),("spectrum",DETAIL)):
        cum = view=="cumul"
        for region,mask in slices.items():
            if region not in ("all","central","forward") and not cum:
                continue
            n,neg,pb,err = hist(pt,h["w_lhe"],group,edges,len(STAGES),mask,info["rel"],cum)
            if not cum and n[:,-1].sum() != mask.sum():
                raise ValueError("incomplete pt bins")
            for i,edge in enumerate(edges):
                lo = 0. if cum else edge
                hi = edge if cum else edges[i+1] if i+1<len(edges) else np.inf
                for j,key in enumerate(STAGES+["total"]):
                    yield dict(tag=tag,region=region,view=view,low=lo,high=hi,part=key,
                               n=n[i,j],neg=neg[i,j],pb=pb[i,j],se_pb=err[i,j])


def check_old(data, info, rows):
    """Compare all printed log bins to the unmodified page-18 input file."""
    tag = info["tag"]
    with (data/"first_dist_runs.csv").open() as f:
        ref, = (r for r in csv.DictReader(f) if r["tag"]==tag)
    if ref["ps_sha256"] != info["source"]["obs"] or ref["lhe_sha256"] != info["source"]["lhe"]:
        raise ValueError("wrong reference hashes")
    with (data/"first_dist_bins.csv").open() as f:
        saved = [r for r in csv.DictReader(f) if (r["tag"],r["var"],r["stage"])==(tag,"born_pt","PS")]
    mine = [r for r in rows if (r["view"],r["region"],r["part"])==("log","all","total")]
    if len(saved)!=len(LOG) or len(mine)!=len(LOG):
        raise ValueError("missing logarithmic bins")
    for a,b in zip(saved,mine):
        for key in ("low","high","n","neg","pb","se_pb"):
            if not np.isclose(float(a[key]),b[key],rtol=1.e-9,atol=1.e-10):
                raise ValueError((tag,key,a[key],b[key]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("tags",nargs="+")
    ap.add_argument("--variant",choices=("nominal","pdf15","nlo15","mggrid","primordial"),default="nominal")
    ap.add_argument("--check",type=Path,help="original table directory for dy_match and dy_anchor")
    args = ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for tag in args.tags:
        if not re.fullmatch("dy_[a-z0-9_]+",tag):
            ap.error("expected DY tag")
        info,h,c,cls=read(args.work,tag,args.variant)
        if args.variant != "nominal":
            tag += "_"+args.variant
            info["tag"] = tag
        rows=list(results(info,h,c,cls))
        if args.check and tag in ("dy_match","dy_anchor"):
            check_old(args.check,info,rows)
        with (args.output/(tag+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (args.output/(tag+".json")).write_text(json.dumps(info,indent=2,default=lambda x:x.item())+"\n")
        print(tag,info["n"],info["signed"],flush=True)


if __name__=="__main__":
    main()
