#!/usr/bin/env python3
"""Generate only the positive variation measure of the compact ISR test.

The F rows are the removed credits. The W and S0 rows are the returned
weight. Each side has exactly half the total mass at each integrand draw.
Use only on a fresh private export and interpret the F rows with a minus
sign *after* showering. This is not a physical event sample. With the
optional accelerated proposal, the audit weights are mandatory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
MG = PARENT.parents[3]


def inject(text):
    def one(s, a, b):
        if s.count(a) != 1:
            raise ValueError(f"unknown observer insertion at {a!r}")
        return s.replace(a, b)

    # Older exports had only the sampled-list branch. An averaged list
    # defers the credit to label_average, bypassing this observer entirely.
    indent = ' ' * 24
    if 'deltar_label_average' in text or 'call label_average(' in text:
        assignment = '      average_labels=deltar_label_average\n'
        text = one(text, assignment, assignment +
                   "      if (average_labels) error stop 'Transfer test needs sampled labels'\n")
        indent += '   '
    restore = 'call ordered%restore(t,ends(1),res(a),projected(a),v1,v2,credit,half_diff)'
    difference = restore.replace('projected(a)', 'projected(a)-plain')
    edits = [
        ('      double precision v1,v2,credit', '      double precision v1,v2,credit,plain'),
        ('      first_norms(8)=reference\n', '''      if (deltar_screen.ne.1.or.share.or..not.deltar_isr_restore.or.deltar_isr_shape.eq.0.or.deltar_ordered)
     $     error stop 'Transfer test only'
      reference=0d0
      first_norms(8)=reference
'''),
        ('         base=nlo(ib)', '         base=0d0'),
        ('               if (deltar_sudakov_remnant) then\n                  do a=1,na',
         '               fin=0d0\n               if (deltar_sudakov_remnant) then\n                  do a=1,na'),
        ('                        if (deltar_isr_shape.ne.0', '''                        plain=projected(a)
                        if (deltar_isr_shape.ne.0'''),
        (f'{indent}{restore}\n{indent}fin(a)=fin(a)+credit',
         f'''! A negative C increases the empty and softer outcomes. Use the
! magnitude of its credit so the MINT target is non-negative.
{indent}{difference}
{indent}if (credit.gt.0d0) error stop 'positive signed F in transfer'
{indent}fin(a)=-credit'''),
        ('               base=base-sum(fin)', '               base=base+sum(fin)'),
        ('               strength(:,p)=y', '               strength(:,p)=k'),
        ('         first_norms(16)=first_norms(16)+neg_survival',
         '''! Remove only cancellations at machine precision. This also
! excludes numerical leakage onto harder marks.
         where(t.ge.deltar_pt0) radiative=0d0
         radiative=max(radiative,0d0)
         w0=max(w0,0d0)
         if(abs(w0+sum(radiative)-base).gt.1d-10*max(1d-24,norm,abs(base)))
     $      error stop 'return differs from removed mass'
         if (base.eq.0d0) then
            radiative=0d0
            w0=0d0
         endif
         reference=reference+2d0*base
         first_norms(16)=first_norms(16)+neg_survival'''),
    ]
    for old,new in edits:
        text=one(text,old,new)
    if max(map(len,text.splitlines()))>132:
        raise ValueError("observer exceeds fixed source width")
    return text


def accelerate(text, boost):
    """Sample min(boost*y, 1), compensating by max(boost*y, 1) in analysis.

    A constant change after cell selection changes neither the proposal nor
    its fitted grid. This strictly private test allows large bound excesses
    and requires the accepted trial records for every event.
    """
    if boost not in (1, 16):
        raise ValueError('unsupported transfer sampler')
    if boost == 1:
        return text
    key = '  end subroutine get_weighted_cell'
    if text.count(key) != 1:
        raise ValueError('unknown private MINT source')
    return text.replace(key, '    upper_bound=upper_bound/16d0\n'+key)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('tag')
    p.add_argument('--events',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cut',type=float,choices=[.5,1.],default=1.)
    p.add_argument('--split',type=int,default=800)
    p.add_argument('--shape',type=int,choices=[1,2],default=2)
    p.add_argument('--boost', type=int, choices=[1,16], default=1,
                   help='private weighted transfer diagnostic, analysis must use mint_audit.dat')
    args=p.parse_args()
    if not args.tag.startswith('dy_flow') or not args.tag[3:].isalnum():
        p.error("use a dedicated name dy_flow...")
    out=args.root.resolve()/'runs'/args.tag
    if out.exists():
        p.error('will not edit existing exports')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MG7_MINT_AUDIT='1')
    cmd=[sys.executable,'-I',str(PARENT/'generate.py'),str(out),'dy',
         '--mode','3','--seed',str(args.seed),'--events',str(args.events),
         '--jobs',str(args.jobs),'--split',str(args.split),'--folds','2',
         '--ordering','2','--common-ceiling','--pt0','2','--isr-cover',
         '--kernel','2','--isr-restore','--hf-guard','--evolution','3',
         '--isr-shape',str(args.shape),'--cut',str(args.cut),'--prepare-only']
    subprocess.run(cmd,check=True,cwd=MG)
    src=out/'SubProcesses'/'deltar_local.f'
    if src.is_symlink() or not src.resolve().is_relative_to(out):
        raise ValueError("expected a private file")
    before=src.read_text()
    after=inject(before)
    src.write_text(after)
    dig=lambda s:hashlib.sha256(s.encode()).hexdigest()
    mint = out/'SubProcesses'/'mint_module.f90'
    if mint.is_symlink() or not mint.resolve().is_relative_to(out):
        raise ValueError('expected a private MINT module')
    old = mint.read_text()
    accelerated = accelerate(old, args.boost)
    if args.boost!=1:
        mint.write_text(accelerated)
    marker = dict(command=cmd, before=dig(before), after=dig(after), boost=args.boost,
                  mint_input=dig(old), mint_observer=dig(accelerated))
    (out/'TRANSFER_ONLY.json').write_text(json.dumps(marker,indent=2)+'\n')
    launch=out.parent/(args.tag+'_run.mg7')
    with launch.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable,'bin/madgraph',str(launch)],stdout=log,stderr=subprocess.STDOUT,
                       check=True,cwd=MG)
    if (not (out/'Events'/'first'/'events.lhe.gz').is_file() or src.read_text()!=after
            or mint.read_text()!=accelerated):
        raise RuntimeError('missing transfer sample')


if __name__=='__main__':
    main()
