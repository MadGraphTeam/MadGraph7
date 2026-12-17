#!/usr/bin/env python3
"""Diagnostic control for the Drell–Yan low-recoil comparison.

Use this only on a new, private --prepare-only export. In the same-grid
test the hard NNPDF driver supplies both the backward PDF ratio and the
continuation shower. The driver freezes on its own interpolation grid.
A zero or negative parton density cannot define a probabilistic history.
Keep such a real in the explicit complement, with its signed weight.
This is deliberately separate from the nominal production comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def change(source):
    edits = (
        ("function evolution(beam,q,ir,jr,ib,jb)",
         "function evolution(beam,q,ir,jr,ib,jb,veto)"),
        ("integer,intent(in) :: beam,ir,jr,ib,jb",
         "integer,intent(in) :: beam,ir,jr,ib,jb\n      logical,intent(out) :: veto"),
        ("      evolution=1d0", "      evolution=1d0\n      veto=.false."),
        ("      if (min(real_fix,real_run,born_fix,born_run).gt.0d0)",
         """      veto=min(real_run,born_run).le.0d0
      if (min(real_fix,real_run,born_fix,born_run).gt.0d0)"""),
        ("evolution(fks_j_d(s),res(a),i,j,is,jb)",
         "evolution(fks_j_d(s),res(a),i,j,is,jb,unavailable(a))"),
        ("fr,beam,xr,max(2d0,q))", "fr,beam,xr,q)"),
        ("fb,beam,xb,max(2d0,q))", "fb,beam,xb,q)"),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"unexpected source near {old}")
        source = source.replace(old,new)
    if max(map(len, source.splitlines())) > 132:
        raise ValueError("fixed-form truncation")
    return source


def prepare(root):
    if root.is_symlink() or not root.name.startswith('dy_mg') or root.parent.name != 'runs':
        raise ValueError('expected private dy_mg... export')
    root = root.resolve()
    mark = root/'ircheck.json'
    if (mark.exists() or (root/'Source/run_card.inc').exists()
            or any((root/'Events').glob('*/events.lhe*'))):
        raise ValueError('use a fresh export')
    expected = ['kernel 2','run_hard False','hf_guard True',
                'pt0 2.0','ordering 2','evolution 1','born_scales True']
    lines = root.with_name(root.name+'_run.mg7').read_text().splitlines()
    if not all(('set run_card deltar_'+arg) in lines for arg in expected):
        raise ValueError('incompatible input prescription')
    choices = [(True,False),(False,True)]
    if not any(f'set run_card deltar_isr_restore {restore}' in lines and
               f'set run_card deltar_project {project}' in lines
               for restore,project in choices):
        raise ValueError('expected either restoration or the projection control')
    src = root/'SubProcesses'
    paths = [src/name for name in ('deltar_local.f','deltar_first.f90')]
    if any(p.resolve()!=p for p in paths):
        raise ValueError('refusing a linked export')
    def pins():
        return {p.name:digest(p) for p in paths}
    before = pins()
    path = paths[0]
    updated = change(path.read_text())
    tmp = path.with_suffix('.new')
    with tmp.open('x') as out:
        out.write(updated)
    tmp.replace(path)
    mark.write_text(json.dumps(dict(mode='mg_common',original=before,final=pins()),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    prepare(parser.parse_args().export)
