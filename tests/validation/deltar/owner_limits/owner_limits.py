#!/usr/bin/env python3
"""Owner FKS partition and resolution diagnostic for guarded Delta-r (mode 1).

Replays MINT step 2 of a completed export in a PRIVATE copy, with an observer
after deltar_apply (every MINT proposal) and after every MINT acceptance test.
Checks that the ordered LHE event digests are unchanged, then analyses:

  * merged H groups (sum_identical_contributions) with several event owners,
    folds or FKS configurations;
  * the owner resolution k_own (deltar_pairing.resolution) against
    k_min = min over all final light partons of the beam pT and over all
    final light pairs of the Durham kT, in the proposal measure;
  * the owner FKS partition S_own recomputed from fks_Sij's d_kl
    (fks_a, fks_b read from fks_powers.inc).

Usage:  owner_limits.py replay EXPORT WORK [--jobs 3] [--nice 18]
        owner_limits.py analyse WORK [--proposals TRACE]
Never touches EXPORT. WORK must not exist for `replay`.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {}
NHEAD = 22
HEAD = ('napply', 'leader', 'owner', 'fold', 'nmem', 'nown', 'nfold', 'nnfks',
        'fks_i', 'fks_j', 'itype', 'start', 'kt', 'damp', 'signed', 'absh',
        'elig', 'oppo', 'moved', 'smoved', 'is', 'keep_alloc')


def records(path):
    """Ordered blake2b digests of each <event> block (header, particles, weights)."""
    with path.open('rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            h = blake2b(digest_size=24)
            for row in f:
                if row.strip() == b'</event>':
                    yield h.digest()
                    break
                h.update(row)
            else:
                raise ValueError(f'{path}: truncated event')


def insert_once(text, anchor, line, *, before=False, replace=False):
    if text.count(anchor) != 1:
        raise ValueError(f'incompatible generator near {anchor!r}')
    new = line if replace else (line + '\n' + anchor if before else anchor + '\n' + line)
    return text.replace(anchor, new)


WRAPPER = """      subroutine deltar_apply(born,xbjrk,valid)
      use owner_limits_obs, only: owner_observe
      include 'nexternal.inc'
      double precision,intent(in) :: born(0:3,nexternal-1),xbjrk(2)
      logical,intent(in) :: valid
      call deltar_apply_orig(born,xbjrk,valid)
      call owner_observe()
      end subroutine

      subroutine deltar_apply_orig(born,xbjrk,valid)"""

BRIDGE = """
      subroutine owner_limits_proposal(vn,hit,f1,f2,bound)
      use owner_limits_obs, only: owner_proposal
      implicit none
      integer vn
      logical hit
      double precision f1,f2,bound
      call owner_proposal(vn,hit,f1,f2,bound)
      end
"""


def instrument(private):
    for name in ('deltar_mint.f', 'mint_module.f90'):
        if (private/name).is_symlink() or (private/name).resolve().parent != private.resolve():
            raise ValueError(f'expected local {name}')
    path = private/'deltar_mint.f'
    text = path.read_text()
    text = insert_once(text, '      subroutine deltar_apply(born,xbjrk,valid)', WRAPPER, replace=True)
    observer = (HERE/'owner_observer.f').read_text()
    path.write_text(observer + '\n' + text + BRIDGE)
    path = private/'mint_module.f90'
    path.write_text(insert_once(path.read_text(), '       call check_upper_bound(vn,found_point)',
                                '       call owner_limits_proposal(vn,found_point,f(1),f(2),bound)'))


def channels_of(export):
    names = [l.split() for l in (export/'SubProcesses/nevents_unweighted').read_text().splitlines()]
    out = {}
    for path, n, xabs, *_ in names:
        if int(n):
            out[str(Path(path).parent)] = (int(n), float(xabs))
    return out


def replay(export, work, jobs, nice):
    export, work = export.resolve(), work.resolve()
    if work.exists() or export in work.parents:
        raise ValueError('WORK must be fresh and outside the export')
    settings = (export/'Cards/FKS_params.dat').read_text()
    if re.search(r'(?im)^#MCGroupHistoryRows\s+\.?t', settings):
        raise ValueError('the owner observer requires MCGroupHistoryRows off')
    if not re.search(r'(?im)^#MCExplicitKLSum\s+\.true', settings):
        raise ValueError('expected MCExplicitKLSum')
    run = (export/'Cards/run_card.dat').read_text()
    if not re.search(r'(?mi)^\s*1\s*=\s*deltar_mode\b', run):
        raise ValueError('expected deltar_mode = 1')
    chans = channels_of(export)
    work.mkdir(parents=True)
    dest = work/'replay'
    shutil.copytree(export, dest, symlinks=True)
    private = dest/'SubProcesses'
    instrument(private)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MG7_MINT_AUDIT='0')
    env.pop('MG7_MC_DECISIONS', None)
    pre = ['nice', '-n', str(nice)]

    def build(proc):
        folder = private/proc
        with (folder/'owner_build.log').open('w') as log:
            subprocess.run(pre + ['make', '-j1', 'madevent_mintMC'], cwd=folder, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def generate(ch):
        folder = private/ch
        assert folder.resolve().is_relative_to(private.resolve())
        (folder/'events.lhe').unlink()
        for f in ('owner_groups.bin', 'owner_mixed.dat', 'owner_proposals.dat', 'owner_sectors.dat'):
            (folder/f).unlink(missing_ok=True)
        request = (folder/'input_app.txt').read_text()
        if [request.splitlines()[i].split()[0] for i in (7, 9, 10)] != ['2', 'all', '1']:
            raise ValueError(f'{ch}: expected scalar step 2')
        with (folder/'owner_run.log').open('w') as log:
            subprocess.run(pre + ['../madevent_mintMC'], cwd=folder, env=env, input=request,
                           stdout=log, stderr=subprocess.STDOUT, text=True, check=True)
        old = list(records(export/'SubProcesses'/ch/'events.lhe'))
        new = list(records(folder/'events.lhe'))
        ok = len(old) == chans[ch][0] and old == new
        print(ch, len(new), 'matched' if ok else 'MISMATCH', flush=True)
        return ch, ok, old, new

    procs = sorted({str(Path(c).parent) for c in chans})
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(build, procs))
        results = list(pool.map(generate, chans))
    ordered = [h for _, _, _, new in results for h in new]
    original = [h for _, _, old, _ in results for h in old]
    summary = {
        'channels': len(results), 'events': len(ordered),
        'all_matched': all(ok for _, ok, _, _ in results),
        'mismatched': [c for c, ok, _, _ in results if not ok],
        'digest_original': hashlib.sha256(b''.join(original)).hexdigest(),
        'digest_replay': hashlib.sha256(b''.join(ordered)).hexdigest(),
    }
    (work/'digests.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not summary['all_matched']:
        raise SystemExit('event digests changed')


# ---------------------------------------------------------------- analysis
def powers(sub):
    text = (sub/'fks_powers.inc').read_text()
    if not re.search(r'(?i)useenergy\s*=\s*\.true\.', text):
        raise ValueError('this partition diagnostic assumes useenergy=.true.')
    def get(k):
        v = re.search(rf'parameter\s*\({k}\s*=\s*([0-9.]+)d([-+]?\d+)\)', text, re.I)
        return float(f'{v.group(1)}e{v.group(2)}')
    return get('fks_a'), get('fks_b'), get('a_h_damp'), get('one_h_damp')


def read_sectors(path):
    sect, pairs = {}, {}
    for line in path.read_text().splitlines():
        t, *v = line.split()
        v = list(map(int, v))
        if t == 'S':
            c, fi, fj, n, fint = v[:5]
            sect[c] = dict(i=fi, j=fj, n=n, integrated=fint, ptype=v[5:5+n], pdg=v[5+n:5+2*n])
        else:
            c, i, cnt, *js = v
            pairs.setdefault(c, []).extend((i, j) for j in js[:cnt])
    for c, s in sect.items():
        seen, unique = set(), []
        for i, j in pairs.get(c, []):
            key = frozenset((i, j))
            if key not in seen:
                seen.add(key)
                unique.append((i, j))
        s['pairs'] = unique
    return sect


def mdot(a, b):
    return a[..., 0]*b[..., 0] - (a[..., 1:]*b[..., 1:]).sum(-1)


def h_damp(z, a_h, one_h):
    z = np.clip(z, 0, 1)
    y = np.clip((z-one_h)/(1-2*one_h), 0, 1)
    v = (1-y)**(2*a_h)/((1-y)**(2*a_h)+y**(2*a_h))
    return np.where(z <= one_h, 1.0, np.where(z >= 1-one_h, 0.0, v))


def kinematics(p, sect, owners, fa, fb, a_h, one_h):
    """k_min, its limit label, python k_own and S_own for rows of one directory."""
    n = p.shape[1]
    sq = p[:, 0, :] + p[:, 1, :]
    s = mdot(sq, sq)
    rs = np.sqrt(s)
    E = mdot(p, sq[:, None, :])/rs[:, None]          # energies in partonic CM
    pt = np.hypot(p[:, :, 1], p[:, :, 2])
    absp = np.linalg.norm(p[:, :, 1:], axis=-1)
    m = len(p)
    kmin = np.full(m, np.inf)
    label = np.full(m, '', dtype=object)
    k_own = np.full(m, np.nan)
    ksing = np.full(m, np.inf)
    slabel = np.full(m, '', dtype=object)
    S_own = np.full(m, np.nan)
    for c in np.unique(owners):
        rows = np.nonzero(owners == c)[0]
        sc = sect[c]
        light = [k for k in range(2, n) if sc['ptype'][k] != 1]
        cand = {}
        for f in light:
            cand[f'beam:{f+1}'] = pt[rows, f]
        for x in range(len(light)):
            for y in range(x+1, len(light)):
                f, g = light[x], light[y]
                cosang = (p[rows, f, 1:]*p[rows, g, 1:]).sum(-1)/(absp[rows, f]*absp[rows, g])
                cand[f'pair:{f+1}-{g+1}'] = np.minimum(absp[rows, f], absp[rows, g])*np.sqrt(np.maximum(0, 2*(1-cosang)))
        names = list(cand)
        arr = np.vstack([cand[k] for k in names])
        kmin[rows] = arr.min(0)
        label[rows] = np.array(names, dtype=object)[arr.argmin(0)]
        # Singular limits only: FKS pairs of the owner configuration (beam pair -> pT,
        # final pair -> Durham) and the soft limit of every final gluon (pT).
        sing = {}
        for k, l in sc['pairs']:
            k, l = sorted((k-1, l-1), reverse=True)        # k final, l possibly incoming
            if l < 2:
                # collinear to THIS beam only: |p_k| sqrt(2(1-cos theta_k,beam)) -> pT_k
                zdir = 1.0 if l == 0 else -1.0
                omc = 1 - zdir*p[rows, k, 3]/absp[rows, k]
                key = f'beam{l+1}:{k+1}'
                sing[key] = np.minimum(sing.get(key, np.inf), absp[rows, k]*np.sqrt(np.maximum(0, 2*omc)))
            else:
                sing[f'pair:{l+1}-{k+1}'] = cand[f'pair:{l+1}-{k+1}']
        for f in light:
            if sc['pdg'][f] == 21:
                sing[f'soft:{f+1}'] = cand[f'beam:{f+1}']
        sn = list(sing)
        sarr = np.vstack([sing[k] for k in sn])
        ksing[rows] = sarr.min(0)
        slabel[rows] = np.array(sn, dtype=object)[sarr.argmin(0)]
        i, j = sc['i']-1, sc['j']-1
        own = pt[rows, i]
        if j >= 2:
            own = np.minimum(own, cand[f'pair:{min(i, j)+1}-{max(i, j)+1}'])
        k_own[rows] = own
        # Partition: S = hfact / sum_pairs d(i,j)/d(k,l), d=(E_k E_l/(rs/2)^2)^a (1-cos)^b.
        def d(k, l):
            ek = E[rows, k]/(rs[rows]/2)
            el = E[rows, l]/(rs[rows]/2)
            omc = mdot(p[rows, k], p[rows, l])/(E[rows, k]*E[rows, l])  # 1-cos (massless)
            return (ek*el)**fa * np.maximum(omc, 0)**fb
        dij = d(i, j)
        inv = np.zeros(len(rows))
        for k, l in sc['pairs']:
            inv += dij/d(k-1, l-1)
        hf = np.ones(len(rows))
        if j >= 2 and sc['pdg'][i] in (21, 22) and sc['pdg'][j] in (21, 22):
            hf = h_damp(E[rows, i]/(E[rows, i]+E[rows, j]), a_h, one_h)
        S_own[rows] = hf/inv
    return kmin, label, k_own, S_own, rs, ksing, slabel


def load_channel(folder):
    n = int(re.search(r'NEXTERNAL\s*=\s*(\d+)', (folder.parent/'nexternal.inc').read_text()).group(1))
    raw = np.fromfile(folder/'owner_groups.bin', dtype='<f8')
    width = NHEAD + 4*n
    if raw.size % width:
        raise ValueError(f'{folder}: truncated group records')
    g = raw.reshape(-1, width)
    prop = np.loadtxt(folder/'owner_proposals.dat', ndmin=2)
    mixed = np.loadtxt(folder/'owner_mixed.dat', ndmin=2) if (folder/'owner_mixed.dat').stat().st_size else np.empty((0, 10))
    return g, prop, mixed, n


def proposal_coefficients(prop, event_unit, nev):
    """Integrate all attempts against 1/U at the observed channel and stream mixture."""
    if (prop.ndim != 2 or not len(prop) or prop.shape[1] != 6 or not np.isfinite(prop).all()
            or not 0. < event_unit < np.inf or nev <= 0
            or not np.isin(prop[:, 1], [1, 2]).all() or not np.isin(prop[:, 2], [0, 1]).all()
            or prop[:, 2].sum() != nev or prop[-1, 2] != 1 or np.any(np.diff(prop[:, 0]) < 0)
            or (prop[:, 5] <= 0.).any() or (prop[:, 3] < 0.).any()):
        raise ValueError('incomplete or invalid observer data, rerun with bound recording')
    ordinary = prop[:, 1] == 2
    hits = prop[:, 2] == 1
    r = prop[:, 3]/prop[:, 5]
    if ((hits & (r == 0)).any() or (~hits & (r >= 1.)).any()
            or (np.diff(ordinary) & ~hits[:-1]).any()):
        raise ValueError('inconsistent MINT hit or stream')
    out = np.zeros(len(prop))
    if ordinary.any():
        total = event_unit*np.count_nonzero(ordinary & hits)
        if total <= 0 or r[ordinary].sum() <= 0:
            raise ValueError('cannot normalize a zero ordinary stratum')
        out[ordinary] = total/r[ordinary].sum()/prop[ordinary, 5]
    return out


def crosscheck_transfers(prop, moved, audit):
    """Check independently recorded point norms before and after the transfer."""
    if (audit.ndim != 2 or audit.shape[0] != len(prop) or audit.shape[1] < 5
            or not np.isfinite(audit[:, :5]).all()
            or not np.array_equal(audit[:, :2], prop[:, 1:3])):
        raise ValueError('the two observers used different proposals')
    before = prop[:, 3]/prop[:, 5]
    signed = prop[:, 4]/prop[:, 5]
    if not np.allclose(audit[:, 2:4], np.column_stack((before, signed)), rtol=1e-11, atol=1e-13):
        raise ValueError('inconsistent absolute or signed norm')
    error = np.abs(before - audit[:, 4] - 2*moved/prop[:, 5])
    if np.any(error > 1e-10*np.maximum(1., before)):
        raise ValueError('S + H absolute reduction differs from twice the H transfer')
    return float(error.max())


def analyse(work, proposals=None):
    work = work.resolve()
    private = work/'replay/SubProcesses'
    digest = json.loads((work/'digests.json').read_text())
    if not digest['all_matched'] or digest['digest_original'] != digest['digest_replay']:
        raise ValueError('replay changed the events')
    export_chans = channels_of(work/'replay')
    if digest['events'] != sum(c[0] for c in export_chans.values()):
        raise ValueError('incomplete event coverage')
    event_unit = sum(v[1] for v in export_chans.values())/sum(v[0] for v in export_chans.values())
    fa, fb, a_h, one_h = powers(private)
    cols = {k: [] for k in ( 'owner', 'fks_i', 'fks_j', 'fold', 'nmem', 'nown', 'nfold', 'nnfks',
                            'start', 'kt', 'damp', 'absh', 'elig', 'moved', 'w', 'kmin', 'label',
                            'k_own_py', 'S_own', 'rs', 'vn', 'ksing', 'slabel')}
    chan_rows = []
    mixed_all = []
    for ch, (nev, xabs) in export_chans.items():
        folder = private/ch
        g, prop, mixed, n = load_channel(folder)
        sect = read_sectors(folder/'owner_sectors.dat')
        coeff = proposal_coefficients(prop, event_unit, nev)
        napply_at = prop[:, 0].astype(int)
        vn = prop[:, 1].astype(int)
        # Map each record to the proposal that evaluated it.
        first = np.r_[0, napply_at[:-1]]
        rec_n = g[:, 0].astype(int)
        idx = np.searchsorted(napply_at, rec_n)         # proposal whose counter reached rec_n
        if (idx >= len(prop)).any() or (napply_at[idx] < rec_n).any() or (first[idx] >= rec_n).any():
            raise ValueError(f'{ch}: record outside a proposal')
        nvn2 = (vn == 2).sum()
        w = coeff[idx]
        if (vn[idx] != 2).any():
            raise ValueError('H group in the separate virtual stream')
        hmass = np.bincount(idx, weights=g[:, 15], minlength=len(prop))
        if np.any(hmass-prop[:, 3] > 1.e-9*np.maximum(prop[:, 3], 1.)):
            raise ValueError('H row mass exceeds the point norm')
        discrepancy = None
        if proposals is not None:
            audit = np.loadtxt(proposals/'replay/SubProcesses'/ch/'sign_proposals.dat', ndmin=2)
            moved = np.bincount(idx, weights=g[:, 18], minlength=len(prop))
            discrepancy = crosscheck_transfers(prop, moved, audit)
        owners = g[:, 2].astype(int)
        p = g[:, NHEAD:].reshape(-1, n, 4)
        kmin, label, k_own, S_own, rs, ksing, slabel = kinematics(p, sect, owners, fa, fb, a_h, one_h)
        for k, col in (('owner', 2), ('fks_i', 8), ('fks_j', 9), ('fold', 3), ('nmem', 4), ('nown', 5),
                       ('nfold', 6), ('nnfks', 7), ('start', 11), ('kt', 12), ('damp', 13), ('absh', 15),
                       ('elig', 16), ('moved', 18)):
            cols[k].append(g[:, col])
        cols['w'].append(w)
        cols['vn'].append(vn[idx])
        codes = np.array([LABELS.setdefault(s, len(LABELS)) for s in label], dtype=np.int16)
        scodes = np.array([LABELS.setdefault(s, len(LABELS)) for s in slabel], dtype=np.int16)
        cols['ksing'].append(ksing)
        cols['slabel'].append(scodes)
        for k, v in (('kmin', kmin), ('label', codes), ('k_own_py', k_own), ('S_own', S_own), ('rs', rs)):
            cols[k].append(v)
        if len(mixed):
            mixed_all.append((ch, mixed))
        asymmetric = abs(p[:, 0, 0]-p[:, 1, 0])/(p[:, 0, 0]+p[:, 1, 0])
        fsr = g[:, 9] > 2
        chan_rows.append(dict(channel=ch, events=nev, xsec_abs=xabs, proposals=len(prop),
                              proposals_vn2=int(nvn2), accepted=int(prop[:, 2].sum()),
                              ordinary_pb=coeff @ prop[:, 3], groups=len(g),
                              absH_pb=(g[:, 15]*w).sum(), moved_pb=(g[:, 18]*w).sum(),
                              fsr_groups=int(fsr.sum()),
                              max_isr_beam_asym=asymmetric[~fsr].max(initial=0.),
                              max_fsr_beam_asym=asymmetric[fsr].max(initial=0.),
                              max_transfer_error=discrepancy))
        del g, p
    D = {k: np.concatenate(v) for k, v in cols.items()}
    out = work/'analysis'
    out.mkdir(exist_ok=True)
    np.savez(out/'rows.npz', labels=np.array(list(LABELS)), **D)
    with (out/'channels.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, lineterminator='\n', fieldnames=list(chan_rows[0]))
        wr.writeheader()
        wr.writerows(chan_rows)
    report(D, mixed_all, chan_rows, out, fa, fb)


def report(D, mixed_all, chan_rows, out, fa, fb):
    w = D['w']
    H = D['absh']*w
    M = D['moved']*w
    E = D['elig']*w
    summary = []

    def add(section, key, value, note=''):
        summary.append(dict(section=section, quantity=key, value=value, note=note))

    ok = np.isfinite(D['k_own_py']) & (D['kt'] > 0)
    rel = np.abs(D['k_own_py'][ok]/D['kt'][ok]-1)
    add('check', 'max |k_own(py)/k_own(fortran)-1|', float(rel.max()), 'frame/definition check')
    add('check', 'S_own not finite (0/0 at exact beam/pair alignment)', int((~np.isfinite(D['S_own'])).sum()))
    add('check', 'S_own outside [0,1]', int(((D['S_own'] < -1e-12) | (D['S_own'] > 1+1e-12)).sum()))
    add('check', 'k_min > k_own (+1e-9 rel)', int((D['kmin'] > D['k_own_py']*(1+1e-9)).sum()),
        'k_min must never exceed k_own')
    add('check', 'groups with a final-state sister', sum(c['fsr_groups'] for c in chan_rows))
    for key in ('max_isr_beam_asym', 'max_fsr_beam_asym', 'max_transfer_error'):
        if chan_rows[0][key] is not None:
            add('check', key, max(c[key] for c in chan_rows))
    add('totals', 'H group records (all proposals)', len(w))
    add('totals', 'H group records in novi stream', int((D['vn'] == 2).sum()))
    add('totals', 'sum |H| corrected for the proposal density [pb]', float(H.sum()))
    add('totals', 'sum eligible |H| [pb]', float(E.sum()))
    add('totals', 'sum moved [pb]', float(M.sum()))

    mo, mf, mn = D['nown'] > 1, D['nfold'] > 1, D['nnfks'] > 1
    for name, mask in (('multi-owner', mo), ('multi-fold', mf), ('multi-nFKS', mn)):
        add('groups', f'{name} groups (count)', int(mask.sum()))
        add('groups', f'{name} groups |H| fraction', float(H[mask].sum()/H.sum()))
        add('groups', f'{name} groups moved fraction', float(M[mask].sum()/max(M.sum(), 1e-300)))
    add('groups', 'members per group max', int(D['nmem'].max()))
    nmix = sum(len(m) for _, m in mixed_all)
    add('groups', 'member lines in mixed groups', nmix)
    if nmix:
        allm = np.concatenate([m for _, m in mixed_all])
        add('groups', 'mixed: max |k_member/k_leader-1|', float(np.max(np.abs(allm[:, 7]/allm[:, 9]-1))))

    Q = D['start']
    valid = Q > 0
    xo = np.where(valid, D['kt']/np.where(valid, Q, 1), np.nan)
    xm = np.where(valid, D['kmin']/np.where(valid, Q, 1), np.nan)
    r = D['kmin']/D['k_own_py']
    add('check', 'k_sing > k_own (+1e-9 rel)', int((D['ksing'] > D['k_own_py']*(1+1e-9)).sum()),
        'resolution() also uses pT_i when (i,beam) is no FKS pair; such rows have no non-owner limit')
    nonowner = r < 1 - 1e-9
    add('resolution', 'moved fraction on rows with k_min<k_own', float(M[nonowner].sum()/M.sum()))
    add('resolution', '|H| fraction on rows with k_min<k_own', float(H[nonowner].sum()/H.sum()))
    for lab, code in LABELS.items():
        sel = nonowner & (D['label'] == code)
        add('resolution', f'moved fraction, non-owner argmin {lab}', float(M[sel].sum()/M.sum()))

    # 2D table of moved weight: k_own/Q bins x k_min/k_own bins
    ob = [0, .01, .03, .1, .3, 1, np.inf]
    rb = [0, 1e-3, 3e-3, .01, .03, .1, .3, .999999999, 1.0000001]
    rows2d = []
    for a, b in zip(ob[:-1], ob[1:]):
        so = valid & (xo >= a) & (xo < b)
        for c, d in zip(rb[:-1], rb[1:]):
            sel = so & (r >= c) & (r < d)
            rows2d.append(dict(kown_over_Q=f'[{a},{b})', kmin_over_kown=f'[{c:.10g},{d:.10g})', n=int(sel.sum()),
                               absH=float(H[sel].sum()), elig=float(E[sel].sum()), moved=float(M[sel].sum()),
                               moved_frac=float(M[sel].sum()/M.sum())))
    with (out/'moved_kown_vs_ratio.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, lineterminator='\n', fieldnames=list(rows2d[0]))
        wr.writeheader()
        wr.writerows(rows2d)

    # Power-law of dM/dlog(k_min/k_own) at small ratio, rows with hard owner (k_own/Q>0.1)
    def slope(weights, sel, lo=1e-3, hi=0.1):
        edges = np.logspace(np.log10(lo), np.log10(hi), 9)
        hst, _ = np.histogram(r[sel], bins=edges, weights=weights[sel])
        cen = np.sqrt(edges[1:]*edges[:-1])
        good = hst > 0
        if good.sum() < 3:
            return np.nan, hst
        return float(np.polyfit(np.log(cen[good]), np.log(hst[good]), 1)[0]), hst
    hard = valid & (xo > 0.1) & nonowner
    for lab_set, tag in ((None, 'all'), ('beam', 'beam-collinear/soft other parton'), ('pair', 'final pair')):
        sel = hard if lab_set is None else hard & np.isin(
            D['label'], [c for s, c in LABELS.items() if s.startswith(lab_set)])
        sH, _ = slope(H, sel)
        sM, _ = slope(M, sel)
        add('scaling', f'dlog|H|/dlog(k_min/k_own), k_own/Q>0.1, {tag}', sH,
            f'partition powers {fa} (soft) and {2*fb} (collinear), distinct from fitted slopes')
        add('scaling', f'dlog moved/dlog(k_min/k_own), k_own/Q>0.1, {tag}', sM)
    # Escape test: moved weight at k_min/Q<0.01 while k_own/Q>0.1
    esc = valid & (xm < 0.01) & (xo > 0.1)
    add('escape', 'moved fraction with k_min/Q<0.01 and k_own/Q>0.1', float(M[esc].sum()/M.sum()))
    add('escape', '|H| fraction with k_min/Q<0.01 and k_own/Q>0.1', float(H[esc].sum()/H.sum()))
    add('escape', 'records with k_min/Q<0.01 and k_own/Q>0.1', int(esc.sum()))
    add('escape', 'max S_own among those', float(np.nanmax(D['S_own'][esc])) if esc.any() else 0.0)
    add('escape', 'min k_min/k_own with moved>0', float(r[(M > 0)].min()))
    for thr in (1e-2, 1e-3):
        sel = M > 0
        add('escape', f'moved fraction with k_min/k_own<{thr:g}', float(M[sel & (r < thr)].sum()/M.sum()))
    # moved vs S_own
    sb = [0, 1e-4, 1e-3, 1e-2, .1, .5, .9, 1.0000001]
    for a, b in zip(sb[:-1], sb[1:]):
        sel = (D['S_own'] >= a) & (D['S_own'] < b)
        add('partition', f'S_own in [{a:g},{b:g}): |H| frac / moved frac',
            f'{H[sel].sum()/H.sum():.4g} / {M[sel].sum()/M.sum():.4g}')
    # owner k bins (review comparison)
    for a, b in zip(ob[:-1], ob[1:]):
        sel = valid & (xo >= a) & (xo < b)
        add('owner_k', f'moved fraction k_own/Q in [{a},{b})', float(M[sel].sum()/M.sum()))
    for a, b in zip(ob[:-1], ob[1:]):
        sel = valid & (xm >= a) & (xm < b)
        add('kmin', f'moved fraction k_min/Q in [{a},{b})', float(M[sel].sum()/M.sum()))
    tot_x = sum(c['xsec_abs'] for c in chan_rows)
    tot_h = sum(c['absH_pb'] for c in chan_rows)
    add('measure', 'integrated |H| / sum of channel cross sections', tot_h/tot_x,
        'Observed hit mixture, unclipped within each stream and channel')
    singular_section(D, H, M, E, Q, valid, xo, add, fa, fb)
    with (out/'summary.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, lineterminator='\n', fieldnames=['section', 'quantity', 'value', 'note'])
        wr.writeheader()
        wr.writerows(summary)
    for row in summary:
        print(f"{row['section']:10s} {row['quantity']:65s} {row['value']}")
    print('2D table:', out/'moved_kown_vs_ratio.csv')


def singular_section(D, H, M, E, Q, valid, xo, add, fa, fb):
    """Repeat the escape/scaling tests with k_sing (FKS-singular limits only)."""
    rs_ = D['ksing']/D['k_own_py']
    xs = np.where(valid, D['ksing']/np.where(valid, Q, 1), np.nan)
    non = rs_ < 1 - 1e-9
    add('singular', 'moved fraction with k_sing<k_own', float(M[non].sum()/M.sum()))
    add('singular', '|H| fraction with k_sing<k_own', float(H[non].sum()/H.sum()))
    for lab, code in LABELS.items():
        sel = non & (D['slabel'] == code)
        if sel.any():
            add('singular', f'moved / |H| fraction, non-owner singular argmin {lab}',
                f'{M[sel].sum()/M.sum():.4g} / {H[sel].sum()/H.sum():.4g}')
    esc = valid & (xs < 0.01) & (xo > 0.1)
    add('singular', 'records k_sing/Q<0.01 & k_own/Q>0.1', int(esc.sum()))
    add('singular', 'moved fraction there', float(M[esc].sum()/M.sum()))
    add('singular', '|H| fraction there', float(H[esc].sum()/H.sum()))
    add('singular', 'eligible fraction there', float(E[esc].sum()/E.sum()))
    add('singular', 'max S_own there', float(np.max(D['S_own'][esc])) if esc.any() else 0.0)
    add('singular', 'max S_own with k_sing/k_own<0.01', float(np.max(D['S_own'][rs_ < 0.01])) if (rs_ < 0.01).any() else 0.0)
    for thr in (0.1, 0.03, 0.01, 0.003):
        sel = rs_ < thr
        add('singular', f'k_sing/k_own<{thr:g}: moved / eligible / |H| fraction',
            f'{M[sel].sum()/M.sum():.3g} / {E[sel].sum()/E.sum():.3g} / {H[sel].sum()/H.sum():.3g}')
    add('singular', 'min k_sing/k_own with moved>0', float(rs_[M > 0].min()))
    hard = valid & (xo > 0.1) & non
    edges = np.logspace(-3, -1, 9)
    cen = np.sqrt(edges[1:]*edges[:-1])
    for name, wts in (('|H|', H), ('eligible', E), ('moved', M)):
        hst, _ = np.histogram(rs_[hard], bins=edges, weights=wts[hard])
        good = hst > 0
        sl = float(np.polyfit(np.log(cen[good]), np.log(hst[good]), 1)[0]) if good.sum() >= 3 else float('nan')
        add('singular', f'dlog {name}/dlog(k_sing/k_own) in [1e-3,0.1], k_own/Q>0.1', sl,
            f'S-partition expectation: soft {fa:g} (fks_a), collinear {2*fb:g} (2 fks_b)')
        add('singular', f'{name} per log bin k_sing/k_own (1e-3..0.1)', ' '.join(f'{v:.3g}' for v in hst))
    # S_own vs ratio: median S_own in decades of k_sing/k_own (hard owner)
    for a, b in ((1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1 - 1e-9)):
        sel = hard & (rs_ >= a) & (rs_ < b)
        if sel.any():
            add('singular', f'S_own median/max for k_sing/k_own in [{a:g},{b:g}), k_own/Q>0.1',
                f'{np.median(D["S_own"][sel]):.3g} / {np.max(D["S_own"][sel]):.3g}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('replay')
    a.add_argument('export', type=Path)
    a.add_argument('work', type=Path)
    a.add_argument('--jobs', type=int, default=3)
    a.add_argument('--nice', type=int, default=18)
    b = sp.add_parser('analyse')
    b.add_argument('work', type=Path)
    b.add_argument('--proposals', type=Path, help='trace_signs.py --proposals output for the same export')
    args = ap.parse_args()
    if args.cmd == 'replay':
        if args.jobs < 1:
            raise SystemExit('expected a positive number of jobs')
        replay(args.export, args.work, args.jobs, args.nice)
    else:
        analyse(args.work, args.proposals)
