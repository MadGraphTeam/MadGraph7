#!/usr/bin/env python3
"""Change the coupling and the scale evolution of the positive-Born ISR law.

The last three interventions change the hard PDF denominator and are
diagnostics of the emission probability. They do not define NLO event weights.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import response_probe as rp
import ir_profile
from survival import sha

NAMES = ("benchmark", "evolution", "damped", "unbound", "one_loop",
         "transport15", "floor13", "transport13", "direct13", "direct15", "born13")
assert len(NAMES) == len(rp.NAMES)


def profile(data):
    keys = ir_profile.read_record(data)
    scal = ir_profile.scales(data)
    if scal["pt0"] != 2.0:
        raise ValueError("this cross-check holds the ISR regulator at 2 GeV")
    for label in ("isr", "fsr"):
        for name, val in dict(alphaSorder=1, alphaSvalue=.118, alphaSuseCMW=0, renormMultFac=1).items():
            if not math.isclose(float(keys[label+"."+name]), val, rel_tol=1e-12):
                raise ValueError(f"unexpected {label} {name}")
    if float(keys["isr.factorMultFac"]) != 1:
        raise ValueError("this comparison uses the evolution scale in the PDFs")
    code = (HERE/"transport.inc").read_text()
    for key, label in [("mc", "MC"), ("mb", "MB"), ("Lambda3", "L3"), ("Lambda4", "L4"), ("Lambda5", "L5")]:
        value = float(keys["isr."+key])
        if not (0 < value == float(keys["fsr."+key]) < (1 if key.startswith("Lambda") else 5)):
            raise ValueError("inconsistent shower scales")
        code = code.replace("@"+label+"@", f"{value:.17e}".replace("e", "d"))
    if "@" in code:
        raise ValueError("unfilled field in coupling")
    return code


SCALE = """                  if (v.ge.5) then
                     pt0=merge(probe_pt0(v),0d0,fks_j_d(s).le.nincoming)
                     fac(a)=profile_alpha(res(a),pt0)/(g_strong(i)**2/(4d0*pi))
                  endif
                  if (fks_j_d(s).le.nincoming) then
                     if (v.ge.6) then
                        fac(a)=fac(a)*transport(fks_j_d(s),res(a),i,j,is,jb,v)
                     else
                        fac(a)=fac(a)*evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)
                     endif
                  endif
                  if (v.eq.11) then
                     if (QCDpower(i).ne.QCDpower(is)+2) error stop 'unexpected coupling power'
                     fac(a)=fac(a)*(g_strong(is)/g_strong(i))**QCDpower(is)
     $                      *spec_ratio(fks_j_d(s),i,j,is)
                  endif
"""


MASS = """                  if (v.ge.4.and.fks_j_d(s).gt.nincoming) then
                     block
                     integer ii,jj
                     double precision mj2,mij,ptorig
                     ii=fks_i_d(s)
                     jj=fks_j_d(s)
                     if (abs(particle_type_d(s,jj)).eq.3.and.particle_type_d(s,ii).eq.8.and.
     $                   law(min(ii,jj))%mass_angle.gt.0d0) then
                        mj2=max(0d0,momenta(0,jj,i)**2-sum(momenta(1:3,jj,i)**2))
                        mij=2d0*(momenta(0,ii,i)*momenta(0,jj,i)-dot_product(momenta(1:3,ii,i),momenta(1:3,jj,i)))
                        ptorig=res(a)
                        if (mij.gt.0d0.and.mj2.gt.64*epsilon(1d0)*momenta(0,jj,i)**2)
     $                      ptorig=ptorig*mij/(mij+mj2)
                        if (ptorig.lt.@CUT@) then
                           res(a)=0d0
                           cycle
                        endif
                     endif
                     end block
                  endif
"""


def instrument(text, coupling, fsr_cut=0.):
    def change(before, after):
        nonlocal text
        text = rp.probe.once(text, before, after, "transport control")
    change("      subroutine local_combine()", coupling+"      subroutine local_combine()")
    anchor = ("                  if (deltar_running.and.deltar_pdf.and.fks_j_d(s).le.nincoming) then\n"
              "                     fac(a)=fac(a)*evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)\n"
              "                  endif\n")
    if not math.isfinite(fsr_cut) or fsr_cut < 0.:
        raise ValueError("invalid FSR threshold")
    guard = MASS.replace("@CUT@", f"{fsr_cut:.17e}".replace("e","d")) if fsr_cut else ""
    change(anchor + rp.SCALE, guard+SCALE)
    change("merge(2,deltar_kernel,v.eq.4.or.v.eq.8.or.v.eq.11)", "merge(2,deltar_kernel,v.ge.4)")
    change("               where (myq(:,1:n).le.10d0) myk(:,1:n)=0d0\n", "")
    change("                     if (probe_t(it).lt.10d0) cycle\n", "")
    if max(map(len, text.splitlines())) > 132:
        raise ValueError("overlong fixed-form line")
    return text


def setup(src, dst, pythia, card, mass_cut=False):
    rp.copy(src, dst)
    sp = dst/"SubProcesses"
    file = sp/"deltar_local.f"
    cutoff = float(ir_profile.read_record(card.read_bytes())["fsr.pTmin"]) if mass_cut else 0.
    file.write_text(instrument(file.read_text(), profile(card.read_bytes()), cutoff))
    lib = pythia/"lib/libpythia8.a"
    cpp = HERE/"transport_pdf.cc"
    obj = sp/"transport_pdf.o"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I"+str(pythia/"include"), "-c", str(cpp), "-o", str(obj)],
                   check=True)
    make = sp/"makefile_fks_dir"
    mark = "$(FC) -o madevent_mintMC $(MINTMC)"
    flags = " ../transport_pdf.o "+str(lib)+" -lstdc++ -ldl"
    make.write_text(rp.probe.once(make.read_text(), mark, mark+flags, "transport libraries"))
    files = [card, lib, cpp, file] + sorted((pythia/"share/Pythia8/pdfdata").glob("NNPDF23*011*_0000.dat"))
    files.append(pythia/"share/Pythia8/pdfdata/NNPDF23_lo_as_0130_qed_0000.dat")
    (dst/"profile.json").write_text(json.dumps({f.name: sha(f) for f in files}, indent=2)+"\n")


def run(src, dst, pythia, card, pattern, mass_cut=False):
    root = pythia.resolve()
    os.environ["DR_PDFDATA"] = str(root/"share/Pythia8/pdfdata")
    rp.run(src, dst, pattern=pattern, prepare=lambda a, b: setup(a, b, root, card, mass_cut))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("pythia", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("--pattern", default="*")
    p.add_argument("--mass-cut", action="store_true", help="apply the profile FSR threshold in variants 4 to 11")
    args = p.parse_args()
    run(args.source, args.dest, args.pythia, args.profile, args.pattern, args.mass_cut)
