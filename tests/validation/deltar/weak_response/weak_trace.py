#!/usr/bin/env python3
"""Stage-2 replay with the weak-response extension of the sign observer.

Runs ../trace_signs.py unchanged (same private copy, same checks: byte-identical
LHE events, scalar generation, closure of the retained weight). The only
difference is the observer: ../sign_trace.f is patched in memory (WEAK_PATCHES)
so that it also writes, without consuming random numbers,

  weak_borns.dat  every selected S or H event with an eligible opposite-sign
                  partner (marked, unmarked, empty or retried trial): S Born
                  legs and colours, original trial seed, start scale, raw,
                  s, pool, base, original and guarded trial pt, moved,
                  capacity-loss and damping-loss fractions;
  weak_pairs.dat  every eligible partner (event, kind, kt, q, amount).

Neither ../sign_trace.f nor ../trace_signs.py is modified or copied.
Outputs in OUT: everything trace_signs.py writes plus weak_borns.dat and
weak_pairs.npz (rows are 0-based trace rows).

  python3 weak_trace.py EXPORT OUT [--jobs 3]
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import trace_signs  # noqa: E402
from analyse_histories import records  # noqa: E402

HEADER = """! Private weak-spectra extension of sign_trace.f: additionally stores
! every eligible S and H Born input (any sign, marked, unmarked or retried)
! in weak_borns.dat and every eligible partner in weak_pairs.dat.
"""

# (old, new): each old text must occur exactly once in sign_trace.f.
WEAK_PATCHES = (
    ('      integer :: soft,unit=0,probe=0,pairs=0,event_index=0,profile=0\n',
     '      integer :: soft,unit=0,probe=0,pairs=0,event_index=0,profile=0\n'
     '      integer :: wborn=0,wpair=0\n'),
    # Keep the Born, ids and seed of every trial, including retried ones.
    ("""      if (size(pt)/=1) error stop 'sign trace needs one trial'
      if (rc==0) then
         trial(js)=pt(1)
         original_pt(js)=pt(1)
         if (.not.allocated(lab)) then
            lab=p
            allocate(ids_saved(size(ids),size(trial)),seed_saved(size(trial)),
     $               colour_saved(2,size(ids)))
            colour_saved=col
         endif
         ids_saved(:,js)=ids
         seed_saved(js)=seed
      else
         trial(js)=-2d0
      endif
""", """      if (size(pt)/=1) error stop 'sign trace needs one trial'
      if (.not.allocated(lab)) then
         lab=p
         allocate(ids_saved(size(ids),size(trial)),seed_saved(size(trial)),
     $            colour_saved(2,size(ids)))
         colour_saved=col
         ids_saved=0
         seed_saved=0
      endif
      if (any(lab/=p).or.any(colour_saved/=col))
     $     error stop 'weak trace: Born differs between rows'
      ids_saved(:,js)=ids
      seed_saved(js)=seed
      if (rc==0) then
         trial(js)=pt(1)
         original_pt(js)=pt(1)
      else
         trial(js)=-2d0
         original_pt(js)=-2d0
      endif
"""),
    # Every eligible partner, also for empty or retried trials.
    ("""            eligible=.true.
            base=base+amount
""", """            eligible=.true.
            base=base+amount
            if (deltar_mode==1) then
               if (wpair==0) open(newunit=wpair,file='weak_pairs.dat',status='replace',action='write')
               write(wpair,'(2(i0,1x),3(es25.16e3,1x))') event_index,kind,xi,q,amount
            endif
"""),
    # Every eligible S or H event, after the loss accounting.
    (""" 900  continue
""", """      if (deltar_mode==1.and.opposite.and.eligible) then
         if (seed_saved(js)<=0) error stop 'weak trace: missing trial input'
         if (wborn==0) open(newunit=wborn,file='weak_borns.dat',status='replace',action='write')
         write(wborn,'(5(i0,1x),12(es25.16e3,1x),*(3(i0,1x),4(es25.16e3,1x)))')
     $        event_index,kind,size(lab,2),seed_saved(js),profile,ebeam,start,raw,s,
     $        pool,base,original_pt(js),pt,loss(0),loss(5),loss(7),
     $        (ids_saved(j,js),colour_saved(:,j),lab(:,j),j=1,size(lab,2))
      endif
 900  continue
"""),
)


def base_observer():
    return Path(trace_signs.__file__).with_name('sign_trace.f').read_text()


def weak_observer():
    text = base_observer()
    for old, new in WEAK_PATCHES:
        if text.count(old) != 1:
            raise ValueError(f'incompatible sign_trace.f near {old.splitlines()[0]!r}')
        text = text.replace(old, new)
    return HEADER + text


def instrument(private, proposals=False, totals_only=False):
    """trace_signs.instrument, then swap the prepended observer for the weak one."""
    if proposals or totals_only:
        raise ValueError('the weak extension supports the plain sign trace only')
    _instrument(private)
    path = private/'deltar_mint.f'
    text, base = path.read_text(), base_observer() + '\n'
    if not text.startswith(base):
        raise ValueError('unexpected instrumented deltar_mint.f')
    path.write_text(weak_observer() + '\n' + text[len(base):])


_instrument = trace_signs.instrument


def channels(export):
    """Channel order and event counts exactly as trace_signs.replay uses them."""
    names = [line.split() for line in
             (export/'SubProcesses'/'nevents_unweighted').read_text().splitlines()]
    return {Path(path).parent: int(n) for path, n, *_ in names if int(n)}


def replay(export, out, jobs):
    export = export.resolve()
    chans = channels(export)
    stale = [p for c in chans for p in (export/'SubProcesses'/c).glob('weak_*.dat')]
    if stale:
        raise ValueError(f'export already holds weak observer files: {stale[:3]}')
    trace_signs.instrument = instrument
    try:
        trace_signs.replay(export, out, jobs)
    finally:
        trace_signs.instrument = _instrument
    collect(out, chans)


def collect(out, chans):
    private = out/'replay'/'SubProcesses'
    with np.load(out/'trace.npz') as t:
        digest = t['digest']
    offset, borns, pairs = 0, [], []
    for c, n in chans.items():
        keys = list(records(private/c/'events.lhe'))
        if len(keys) != n or any(k != d.tobytes() for k, d in zip(keys, digest[offset:offset+n])):
            raise AssertionError(f'{c}: event order differs from trace.npz')
        path = private/c/'weak_borns.dat'
        for line in (path.read_text().splitlines() if path.exists() else []):
            index, body = line.split(maxsplit=1)
            i = int(index) - 1
            borns.append(f'{offset+i} {keys[i].hex()} {body}')
        path = private/c/'weak_pairs.dat'
        wp = np.loadtxt(path, ndmin=2) if path.exists() else np.empty((0, 5))
        if not np.isfinite(wp).all() or not ((wp[:, 0] >= 1) & (wp[:, 0] <= n)).all():
            raise AssertionError(f'{c}: invalid weak partner rows')
        wp[:, 0] += offset - 1
        pairs.append(wp)
        print(c, n, 'events', len(wp), 'weak pairs', flush=True)
        offset += n
    if offset != len(digest):
        raise AssertionError('channels do not cover the trace')
    (out/'weak_borns.dat').write_text(''.join(r+'\n' for r in borns))
    wp = np.concatenate(pairs, axis=0)
    np.savez_compressed(out/'weak_pairs.npz', row=wp[:, 0].astype(int), kind=wp[:, 1].astype(int),
                        kt=wp[:, 2], q=wp[:, 3], amount=wp[:, 4])
    print('weak borns', len(borns), 'weak pairs', len(wp), 'event fingerprint',
          hashlib.sha256(b''.join(d.tobytes() for d in digest)).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('export', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--observer', action='store_true', help='only print the patched observer')
    a = p.parse_args()
    if a.observer:
        sys.stdout.write(weak_observer())
    else:
        replay(a.export, a.out.resolve(), a.jobs)
