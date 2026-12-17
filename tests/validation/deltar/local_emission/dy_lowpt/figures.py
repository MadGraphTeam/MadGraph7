#!/usr/bin/env python3
"""Render the low-pT comparison as standalone HTML with embedded measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edge_test
import floor_response
import handoff_steps
import study


def make_recoil(samples, group, description, ref, a, b, q=1., original=None, profile="D₂"):
    r = samples[ref]
    tags = ([original] if original else []) + [a,b]
    data = dict(label=group, description=description, profile=profile, q=q, regions={}, edges=study.LOG[:14])
    for region in ('all','central','forward'):
        out = {}
        for tag in tags:
            sample = samples[tag]
            bins = [study.rates(sample,r,region,x,y) for x,y in zip(data["edges"],data["edges"][1:])]
            step, = (p for p in edge_test.scan(sample,r) if p["width"]=="log" and
                     p["region"]==region and p["q"]==q)
            out["dref"] = [[v["ref_pb"]/(v["hi"]-v["lo"]),v["ref_se_pb"]/(v["hi"]-v["lo"])]
                           for v in bins]
            if any(v["ratio"]=="" for v in bins):
                raise ValueError(f'empty reference bin for {group} and {region}')
            summary = [study.rates(sample,r,region,low,high)
                       for low,high in ((0.,study.POS),(study.POS,1.),(0.,1.),(0.,2.))]
            out[tag] = dict(spectrum=[[v["value_pb"]/(v["hi"]-v["lo"]),v["se_pb"]/(v["hi"]-v["lo"])]
                                      for v in bins], curve=[[v["ratio"],v["ratio_se"]] for v in bins],
                            step=[step["step"],step["step_se"]],
                            sigma=[[v["value_pb"],v["se_pb"]] for v in summary])
        out["ref"] = [[v["ref_pb"],v["ref_se_pb"]] for v in summary]
        delta, = (p for p in edge_test.scan(samples[b],r,samples[a]) if p["width"]=="log" and
                  p["region"]==region and p["q"]==q)
        out["change"] = [delta["step"],delta["step_se"]]
        data["regions"][region] = out
    data["tags"] = tags
    return data


def make_survival(path):
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if float(r["t"])>5.:
                continue
            s = out.setdefault(r["subset"],dict(n=int(r["n"]),rows=[]))
            keys = ["reference","bare_t","generator","continued"]
            s["rows"].append([float(r["t"])]+[[float(r[k]),float(r[k+"_se"])] for k in keys])
    if set(out) != {"light","forward","central"}:
        raise ValueError("missing Born controls")
    return out


def profile(t,q,hard=91.188,alpha=.23920589):
    """Illustration at a fixed light-quark Born mass, not a fit."""
    if t<=q:
        return [t,0.,0.]
    if t>=2.:
        return [t,1.,1.]
    x=(t-q)/(2.-q)
    a=8*alpha/(3*math.pi)
    l=-math.log(x)
    h=max(0.,math.log(hard/(2.-q)))
    return [t,math.exp(-a*l*l),math.exp(-a*(l*l+2*h*(l-1+x)))]


def make_balance(samples, folder):
    """Compare both PDF conventions before and after D2, in absolute pb."""
    keys = ('light_arrival','light_conditional','heavy_net','other','total')
    result = {}
    for mode,tags in floor_response.FILES.items():
        result[mode] = {tag:{} for tag in tags[:2]}
        for r in floor_response.analyze(samples,folder,mode,tags[:2]):
            result[mode][r['tag']][r['bin']] = [[r[k],r[k+'_se']] for k in keys]
    return [list(r.values()) for r in result.values()]


def make_steps(samples, source):
    """Step per class, with shared-denominator errors on the change."""
    with source.open() as f:
        rows = list(handoff_steps.analyze(list(csv.DictReader(f)), samples))
    result = []
    for _, base, profiled, _ in handoff_steps.CASES:
        if profiled:
            result.append([[[r['step_pp'],r['se_pp']] for r in rows
                            if r['tag']==t and r['minus']==k]
                           for t,k in ((base,''), (profiled,''), (profiled,base))])
    return result


def render(target,samples,survival,options,handoff=None,classes=None):
    data=dict(recoil=[make_recoil(samples,*args) for args in options],
              sv=make_survival(survival),
              steps=make_steps(samples,classes) if classes else [],
              balance=make_balance(samples, handoff) if handoff else [],
              functions=[[profile(j/80.,q) for j in range(201)] for q in (1.,.5)])
    template=(HERE/"figure.html").read_text()
    if template.count("/*INPUTS*/")!=1:
        raise ValueError("missing template insertion")
    target.write_text(template.replace("/*INPUTS*/",json.dumps(data,separators=(',',':'),allow_nan=False)))


OPTIONS = (
    ("Nominal","Hard nn23nlo PDF and Pythia set 13. No primordial transverse momentum.",
     "refdeep","livedeep","shape2",1.,"igo"),
    ("Weaker profile","D₁ retains only the local double logarithm. Other nominal settings are unchanged.",
     "refdeep","livedeep","shape1",1.,None,"D₁"),
    ("Lower floor","Light-quark handoff at 0.5 GeV. The infrared window ends at 2 GeV.",
     "refdeep","qhalf","shapehalf",.5),
    ("Same PDF","Diagnostic with the MG nn23nlo grid in both stages and Born-scale transport.",
     "refdeep_mggrid","mgexact_mggrid","mgshaped_mggrid"),
    ("Primordial kT","Same nominal samples with the Pythia primordial transverse momentum switched on.",
     "refdeep_primordial","livedeep_primordial","shape2_primordial"),
)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--input",type=Path,default=HERE/"evidence")
    a=p.parse_args()
    render(a.output,study.read(a.input),a.input/"survival.csv",
           OPTIONS,a.input/"handoff",a.input/"boundary/classes.csv")
