#!/usr/bin/env python3
"""Prepare a fresh validation export with a controlled change of first-emission scales.

The file produced by generate.py --prepare-only must still be unintegrated.
Use a separate export per intervention. Native M, R, H*, the projected NLO
weight, the grids of other exports and the Pythia continuation are untouched.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transport_probe as tp

NATIVE = """               if (deltar_running.and.deltar_pdf.and.fks_j_d(s).le.nincoming) then
                  fac(a)=fac(a)*evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)
               endif
"""
SHOWER = """               pt0=merge(deltar_pt0,0d0,fks_j_d(s).le.nincoming)
               fac(a)=profile_alpha(res(a),pt0)/(g_strong(i)**2/(4d0*pi))
"""
BORN = """               if (QCDpower(i).ne.QCDpower(is)+2) error stop 'unexpected coupling power'
               fac(a)=fac(a)*(g_strong(is)/g_strong(i))**QCDpower(is)
     $                *spec_ratio(fks_j_d(s),i,j,is)
"""
GUARD = """               if (is.eq.0) error stop 'missing Born carrier'
               if (.not.deltar_running.or..not.deltar_pdf.or.deltar_run_hard.or.deltar_kernel.ne.2)
     $            error stop 'incompatible transport control settings'
"""


def once(text, key, val):
    return tp.rp.probe.once(text, key, val, "transport scale study")


def patch(text, data, born, alpha, pdf):
    if not (born or alpha or pdf):
        raise ValueError("select at least one intervention")
    if pdf not in (0, 13, 15):
        raise ValueError("unsupported shower PDF")
    defs = tp.rp.SPECTATOR if born else ""
    if alpha or pdf:
        code = tp.profile(data)
        pos = code.index("      double precision function profile_alpha")
        defs += (code[:pos] if pdf else "") + (code[pos:] if alpha else "")
    entry = "      subroutine local_combine()"
    text = once(text, entry, defs+entry)
    update = GUARD
    if alpha or pdf:
        update += "               if (deltar_pt0.ne.2d0.or.deltar_qcut.lt.1d0) error stop 'incompatible infrared settings'\n"
    if alpha:
        update += SHOWER
    if pdf:
        mode = 8 if pdf == 13 else 6
        update += NATIVE.replace("evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)",
                                 f"transport(fks_j_d(s),res(a),i,j,is,jb,{mode})")
    else:
        update += NATIVE
    if born:
        update += BORN
    anchor = NATIVE
    if "mg7_deltar_alpha_v1" in text:
        anchor = NATIVE.replace("max(2d0,res(a))", "res(a)")
        update = ("               if (deltar_evolution.ne.0) error stop 'use a native baseline for intervention'\n"
                  + update)
    text = once(text, anchor, update)
    if max(map(len, text.splitlines())) > 132:
        raise ValueError("overlong fixed-form line")
    return text


def export_pdf_source():
    code = (HERE/"transport_pdf.cc").read_text()
    code = once(code, "  auto dir = std::getenv",
                '#ifdef TRANSPORT_DATA_DIR\n  return TRANSPORT_DATA_DIR;\n#else\n  auto dir = std::getenv')
    code = once(code, "  return std::string(dir);", "  return std::string(dir);\n#endif")
    return code


def prepare(dst, pythia, profile, born, alpha, pdf):
    sp = dst/"SubProcesses"
    f = sp/"deltar_local.f"
    out = dst/"transport.json"
    if (out.exists() or not f.is_file() or f.is_symlink() or
            list(sp.glob("P*/G*/mint_grids")) or list(sp.glob("P*/madevent_mintMC")) or
            (dst/"Source/run_card.inc").exists() or dst.resolve() not in f.resolve().parents):
        raise ValueError("use a fresh, private export")
    settings = dict(born=born, alpha=alpha, pdf=pdf, native=tp.sha(f))
    files = []
    data = None
    if alpha or pdf:
        data = profile.read_bytes()
        files.append(profile)
    new = patch(f.read_text(), data, born, alpha, pdf)
    if pdf:
        lib = pythia/"lib/libpythia8.a"
        cpp = sp/"transport_pdf.cc"
        code = export_pdf_source()
        with cpp.open("x") as file:
            file.write(code)
        obj = sp/"transport_pdf.o"
        make = sp/"makefile_fks_dir"
        if make.is_symlink() or dst.resolve() not in make.resolve().parents:
            raise ValueError("makefile outside export")
        mark = "$(FC) -o madevent_mintMC $(MINTMC)"
        flags = " ../transport_pdf.o "+str(lib)+" -lstdc++ -ldl"
        updated = once(make.read_text(), mark, mark+flags)
        subprocess.run(["c++", "-std=c++17", "-O2", "-I"+str(pythia/"include"),
                        '-DTRANSPORT_DATA_DIR="../.."', "-c", str(cpp), "-o", str(obj)], check=True)
        for name in ("NNPDF23_lo_as_0130_qed_0000.dat", "NNPDF23_nlo_as_0119_qed_0000.dat"):
            if (sp/name).exists() or (sp/name).is_symlink():
                raise FileExistsError(sp/name)
            shutil.copy2(pythia/"share/Pythia8/pdfdata"/name, sp/name)
            files.append(sp/name)
        make.write_text(updated)
        files += [cpp, lib, obj, make]
    f.write_text(new)
    settings["files"] = {p.name: tp.sha(p) for p in files+[f]}
    out.write_text(json.dumps(settings, indent=2)+"\n")
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("--pythia", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--born", action="store_true")
    p.add_argument("--alpha", action="store_true")
    p.add_argument("--pdf", type=int, choices=(13, 15), default=0)
    a = p.parse_args()
    if (a.alpha or a.pdf) and not a.profile:
        p.error("supply the common --profile")
    if a.pdf and not a.pythia:
        p.error("provide the Pythia directory for --pdf")
    prepare(a.export.resolve(), a.pythia.resolve() if a.pythia else None, a.profile, a.born, a.alpha, a.pdf)
