#!/usr/bin/env python3
"""Add a crossed, doubly damped real restoration to a fresh validation export."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def patch(source):
    def replace(a, b):
        nonlocal source
        if source.count(a) != 1:
            raise ValueError("missing or repeated anchor "+a)
        source = source.replace(a, b)

    mark = '      subroutine local_setup(capacity,split)'
    replace(mark, (HERE/"recover.inc").read_text() + mark)
    check = "      if (deltar_ordered.and..not.deltar_sudakov_remnant)"
    replace(check, """      if (.not.deltar_project.or..not.deltar_sudakov_remnant.or.deltar_kernel.eq.0.or.
     $    deltar_pt0.le.0d0.or.deltar_fsr_ptmin.gt.0d0) error stop 'Validation: invalid restoration settings'
""" + check)
    replace('fx1,fx2,half_diff,pt0,shortfall,neg_survival',
            'fx1,fx2,half_diff,pt0,shortfall,neg_survival,el,er,extra')
    replace('k(:),y(:),fin(:)', 'k(:),y(:),fin(:),recover(:)')
    replace('y(na),fin(na))', 'y(na),fin(na),recover(na))')
    replace('y,fin,radiative,', 'y,fin,recover,radiative,')
    replace('         if (deltar_ordered) call ordered%reset(na,ny)', '         call ordered%reset(na,ny)')
    replace('            fin=0d0', '            fin=0d0\n            recover=0d0')
    mark = "! In X units, the hazard removed by the cap."
    replace(mark, """! Only the X folds carry the restored term. It is the exact
! part projected in split_real, before the proposal screen.
               if (f.le.naux.and.pt0.gt.0d0.and.flat.gt.0d0.and.law(leg)%density(sites(:,f)).gt.0d0) then
                  do a=lo,hi
                     if (res(a).le.q0.or.r(a).le.0d0) cycle
                     recover(a)=(pt0/hypot(res(a),pt0))**2*min(r(a),deltar_ratio*max(0d0,m(a)))
                  enddo
               endif
""" + mark)
    replace("""                     if (fin(a).eq.0d0) cycle
                     fx1=fin(a)*survival_above(res(a),t(:,:ends(1)),hazard(:,:ends(1)),deltar_screen)
                     fx2=fin(a)*survival_above(res(a),t(:,ends(1)+1:),hazard(:,ends(1)+1:),deltar_screen)""",
            """                     if (fin(a).eq.0d0.and.recover(a).eq.0d0) cycle
                     el=survival_above(res(a),t(:,:ends(1)),hazard(:,:ends(1)),deltar_screen)
                     er=survival_above(res(a),t(:,ends(1)+1:),hazard(:,ends(1)+1:),deltar_screen)
                     fx1=fin(a)*el
                     fx2=fin(a)*er""")
    mark = '                     fin(a)=0.5d0*(fx1+fx2)'
    replace(mark, mark + """
                     if (recover(a).ne.0d0) then
                        call recover_double(ordered,t,ends(1),res(a),recover(a),el,er,extra,half_diff)
                        fin(a)=fin(a)+extra
                     endif""")
    if max(map(len, source.splitlines())) > 132:
        raise ValueError("fixed-form column overflow")
    return source


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(root):
    f = root/"SubProcesses/deltar_local.f"
    manifest = root/"recovery.json"
    if (f.is_symlink() or root.resolve() not in f.resolve().parents or not f.is_file()
            or manifest.exists() or any(root.glob("SubProcesses/P*/GF*/mint_grids"))):
        raise ValueError("need a fresh export")
    text = f.read_text()
    if 'deltar_isr_restore' in text:
        raise ValueError('this export supports deltar_isr_restore directly, regenerate with --isr-restore')
    changed = patch(text)
    with manifest.open("x") as out:
        json.dump({"source": sha(text), "restored": sha(changed)}, out, indent=2)
    f.write_text(changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    prepare(parser.parse_args().export.resolve())
