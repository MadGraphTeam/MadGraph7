#!/usr/bin/env python3
"""Read-only audit of an MG7 MC@NLO-Delta(-r) LHE file, by event class.

Classes: S0, W, F (deltar_mode 3, from the ``DR3 <kind> <scale>`` field of
the ``#aMCatNLO`` line), otherwise S and H from the S/H tag.

For deltar_mode 3 the audit is for deltar_shower_start = 0, where an F event
starts at the scale of its own splitting. It stops if the run card in the
header has another value or no line for this setting.

Checks per event (nothing is ever written to the input):
  tag       S/H tag present; in a mode 3 file a DR3 field on every event,
            its kind consistent with the S/H tag and its scale > 0
  mult      coloured final multiplicity: Born for S/S0, Born+1 for H/W/F
  scalup    SCALUP of the event line equals the DR3 ceiling (8 digits)
  q0        no ceiling below the technical cut q0. S0 without incoming c/b:
            ceiling = q0. S0 with incoming c/b: ceiling = q0 ('q0' rule) or
            max(q0, sqrt(2) m_Q) (MG7 shower_floor, 'floor' rule); any other
            value above q0 is reported as rule 'other', not flagged
  scales    every scalup_i_j > 0 and <= any explicit common ceiling.
            Native H events with SCALUP=-1 have no common ceiling.
            Check their particle starts, the minima of the directed scales.
  colour    each tag used exactly twice with consistent orientation,
            gluons octets, quarks triplets, no colour on singlets
  momentum  4-momentum conservation of incoming versus final particles
  beam      two incoming partons, each g/d/u/s/c/b, along the beam axis with
            0 < x <= 1, also for the incoming momenta rebuilt from the final
            state (beam energies from the run card); Pythia skips other
            events (e.g. an incoming top) and reads the next one
  resol     W/F: the ceiling equals max(q0, q) for MG7's resolution q of
            one candidate splitting. Read deltar_ordering from the run card.
            Mode 0 uses ISR kT and FSR min(Ei,Ej) sqrt(2(1-cos)).
            Mode 1 uses the ISR or global-FSR evolution momentum.
            Mode 2 also caps the ISR complement start at beam kT.
            --mass-replay checks the original scale and the post-adjustment
            LHE kinematics separately, using mass_replay.py on the export.
  heavy     incoming c/b legs: regime of Pythia's start scale t of that leg
            (frozen: t^2 < 1.1 m^2, no ISR at all on that leg; floor:
            t = sqrt(2) m within 1e-6, the MG7 shower_floor, forced
            g->QQbar in [m, sqrt(2) m]; compressed: t^2 < 2 m^2, forced
            g->QQbar in [m, t]; regular). m = max(1.2|4.0, MC mass)
Diagnostics: Pythia's ISR evolution pT of the explicit emission for both
beam sides (min over sides) divided by the ceiling.

Nothing depends on the numerical value of q0: it is read from the header
(deltar_qcut) or else from the S0 events (their smallest ceiling).
"""

import argparse
import csv
import gzip
from hashlib import blake2b
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ATTR = re.compile(r"(\w+)\s*=\s*['\"]([^'\"]*)['\"]")
HEAVY_MIN = {4: 1.2, 5: 4.0}        # SimpleSpaceShower MCMIN, MBMIN
HEAVY_EVOL, HEAVY_THRESHOLD = 1.1, 2.0   # HEAVYPT2EVOL, C/BTHRESHOLD
REL_DIGITS = 2e-8                    # 8 significant digits in the file
CLASSES = ('S0', 'W', 'F', 'S', 'H', '?')
LIGHT = 10.   # GeV: partons below may be massless in MG7 (c, b with MC masses)


def fdouble(text):
    return float(text.replace('D', 'E').replace('d', 'e'))


def open_text(path):
    path = Path(path)
    with path.open('rb') as f:
        magic = f.read(2)
    if magic == b'\x1f\x8b':
        return gzip.open(path, 'rt')
    return path.open('r')


def block(text, tag):
    m = re.search(r'<%s[^>]*>(.*?)</%s>' % (tag, tag), text, re.S | re.I)
    return m.group(1) if m else ''


def parse_header(text):
    run = {}
    for line in block(text, 'MGRunCard').splitlines():
        line = line.split('!')[0].split('#')[0]
        if '=' in line:
            v, k = line.split('=', 1)
            k = k.strip().lower()
            if k and ' ' not in k:
                run[k] = v.strip()
    contract = {}
    for line in block(text, 'MCatNLOMatching').splitlines():
        line = line.split('#')[0]
        if '=' in line:
            k, v = line.split('=', 1)
            contract[k.strip().lower()] = v.strip()
    masses = {}
    for line in block(text, 'MonteCarloMasses').splitlines():
        p = line.split()
        if len(p) == 2:
            masses[int(p[0])] = fdouble(p[1])
    return run, contract, masses


def events(path):
    """Yield (header_text, None) once, then event dictionaries."""
    head, ev, inside, started = [], [], False, False
    with open_text(path) as f:
        for line in f:
            s = line.strip()
            if not started:
                if s.startswith('<init'):
                    started = True
                    yield ''.join(head), None
                else:
                    head.append(line)
                continue
            if s.startswith('<event'):
                inside, ev = True, []
                continue
            if s.startswith('</event'):
                inside = False
                yield None, parse_event(ev)
                continue
            if inside:
                ev.append(line)


def parse_event(lines):
    lines = [l for l in lines if l.strip()]
    h = lines[0].split()
    e = dict(nup=int(h[0]), weight=fdouble(h[2]), scalup=fdouble(h[3]),
             aqcd=fdouble(h[5]) if len(h) > 5 else float('nan'),
             parts=[], isorh=0, dr3=-1, dr3_scale=float('nan'), scales={},
             has_scales=False)
    for l in lines[1:1 + e['nup']]:
        p = l.split()
        e['parts'].append(dict(id=int(p[0]), st=int(p[1]), m1=int(p[2]),
                               m2=int(p[3]), col=int(p[4]), acol=int(p[5]),
                               p=[fdouble(x) for x in p[6:10]],
                               m=fdouble(p[10])))
    rest = lines[1 + e['nup']:]
    for l in rest:
        s = l.strip()
        if s.startswith('#aMCatNLO'):
            t = s.split()
            e['isorh'] = int(t[1])
            if 'DR3' in t:
                k = t.index('DR3')
                e['dr3'] = int(t[k + 1])
                e['dr3_scale'] = fdouble(t[k + 2])
        elif s.startswith('<scales'):
            e['has_scales'] = True
            e['scales'] = {k: fdouble(v) for k, v in ATTR.findall(s)}
    return e


def minkowski(a, b):
    return a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]


def boost_to_rest(p, frame):
    """Boost p into the rest frame of four-vector frame=(px,py,pz,E)."""
    m2 = minkowski(frame, frame)
    m = math.sqrt(max(m2, 0.))
    bx, by, bz = (-frame[0] / frame[3], -frame[1] / frame[3], -frame[2] / frame[3])
    b2 = bx * bx + by * by + bz * bz
    if b2 <= 0.:
        return list(p)
    g = 1. / math.sqrt(1. - b2)
    bp = bx * p[0] + by * p[1] + bz * p[2]
    g2 = (g - 1.) / b2
    return [p[0] + g2 * bp * bx + g * bx * p[3],
            p[1] + g2 * bp * by + g * by * p[3],
            p[2] + g2 * bp * bz + g * bz * p[3],
            g * (p[3] + bp)]


def colour_type(pid):
    a = abs(pid)
    if a == 21:
        return 8
    if 1 <= a <= 6:
        return 3
    return 1


def shower_floor(parts, mass):
    """MG7 deltar_local.f shower_floor: sqrt(2) m_Q for incoming c/b, else 0."""
    ids = {abs(p['id']) for p in parts if p['st'] == -1}
    return max([math.sqrt(HEAVY_THRESHOLD) * mass[f] for f in (4, 5) if f in ids], default=0.)


def check_colour(parts):
    """Return a list of colour problems (empty if consistent)."""
    bad = []
    flow = defaultdict(lambda: [0, 0])   # tag -> [as 'colour out', as 'anticolour out']
    for i, q in enumerate(parts, 1):
        if q['st'] not in (-1, 1):
            if q['col'] or q['acol']:
                if colour_type(q['id']) == 1:
                    bad.append('colour on singlet %d' % i)
            continue
        ct = colour_type(q['id'])
        c, a = q['col'], q['acol']
        if ct == 1 and (c or a):
            bad.append('colour on singlet %d' % i)
        if ct == 8 and (not c or not a or c == a):
            bad.append('gluon %d not an octet' % i)
        if ct == 3:
            if q['id'] > 0 and (not c or a):
                bad.append('quark %d colour' % i)
            if q['id'] < 0 and (c or not a):
                bad.append('antiquark %d colour' % i)
        # Crossing: incoming colour = outgoing anticolour.
        if q['st'] == 1:
            if c:
                flow[c][0] += 1
            if a:
                flow[a][1] += 1
        else:
            if c:
                flow[c][1] += 1
            if a:
                flow[a][0] += 1
    for tag, (n1, n2) in flow.items():
        if n1 != 1 or n2 != 1:
            bad.append('tag %d used (%d,%d)' % (tag, n1, n2))
    return bad


def pythia_scales(e):
    """Per-particle start scales and the process scale as Pythia 8.318 sets
    them from <scales> (LesHouches.cc: scalup_i_* belongs to particle i)."""
    per = {}
    for k, v in e['scales'].items():
        if not k.startswith('scalup_'):
            continue
        ids = [int(x) for x in k.split('_')[1:] if x.lstrip('-').isdigit()]
        if not ids or ids[0] <= 0 or ids[0] > e['nup']:
            continue
        i = ids[0]
        if abs(e['parts'][i - 1]['st']) != 1 or not v > 0.:
            continue
        per[i] = min(per.get(i, v), v)
    proc = max(per.values()) if per else -1.
    return per, proc


def isr_pt_evol(pa, pb, pc):
    """Pythia's ISR evolution pT of emitting c from side a (massless):
    pT2 = (1 - z) Q2 with Q2 = 2 pa.pc and z = (pa + pb - pc)^2 / (pa + pb)^2."""
    s = minkowski([pa[i] + pb[i] for i in range(4)], [pa[i] + pb[i] for i in range(4)])
    r = [pa[i] + pb[i] - pc[i] for i in range(4)]
    sb = minkowski(r, r)
    q2 = 2. * minkowski(pa, pc)
    if s <= 0.:
        return float('nan')
    return math.sqrt(max(0., (1. - sb / s) * q2))


def evolution_pt(frame, pi, pj, mj=None):
    """Inverse shower evolution scale. A missing sister mass denotes ISR.

    The emitted FKS parton is massless in the partonic calculation. Keep
    that convention also when replaying the scale on reshuffled momenta.
    """
    s = minkowski(frame, frame)
    di = minkowski(frame, pi)
    mij = 2. * minkowski(pi, pj)
    if min(s, di, mij) <= 0.:
        return 0.
    if mj is None:
        return math.sqrt((2. * di / s) * mij)
    dj = minkowski(frame, pj)
    if dj <= 0.:
        return 0.
    shift = mj * mj * di / mij
    # Stable when the emitted gluon takes little energy.
    omz = (di + shift) / (di + dj)
    z = (dj - shift) / (di + dj)
    return math.sqrt(max(0., z * omz * mij))


def resolution_candidates(e, ordering=0, cls=None):
    """Return each possible FKS history in the specified ordering variable."""
    if ordering not in (0, 1, 2):
        raise ValueError(f'unknown deltar_ordering {ordering}')
    parts = e['parts']
    inc = [q for q in parts if q['st'] == -1]
    fin = [(i, q) for i, q in enumerate(parts, 1) if q['st'] == 1 and colour_type(q['id']) != 1]
    out = []
    if len(inc) != 2:
        return out
    frame = [inc[0]['p'][k] + inc[1]['p'][k] for k in range(4)]
    # The LHE carries Monte Carlo masses (c, b massive) while MG7 may treat
    # c and b as massless: every parton lighter than LIGHT may be FKS i.
    for i, q in fin:
        if q['m'] < LIGHT:
            if ordering:
                for j, beam in enumerate(inc, 1):
                    pt = evolution_pt(frame, q['p'], beam['p'])
                    if ordering == 2 and cls == 'F':
                        pt = min(pt, math.hypot(q['p'][0], q['p'][1]))
                    out.append(('isr', i, j, pt))
            else:
                out.append(('isr', i, 0, math.hypot(q['p'][0], q['p'][1])))
    for a in range(len(fin)):
        for b in range(len(fin)):
            if a == b:
                continue
            i, qi = fin[a]
            j, qj = fin[b]
            if qi['m'] >= LIGHT:       # FKS i is massless
                continue
            if ordering:
                out.append(('fsr', i, j, evolution_pt(frame, qi['p'], qj['p'], qj['m'])))
                continue
            if j < i and qj['m'] < LIGHT:  # symmetric for two light partons
                continue
            pi = boost_to_rest(qi['p'], frame)
            pj = boost_to_rest(qj['p'], frame)
            ei, ej = pi[3], pj[3]
            if min(ei, ej) <= 0.:
                continue
            ang = 1. - (pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2]) / (ei * ej)
            out.append(('fsr', i, j, min(ei, ej) * math.sqrt(max(0., 2. * ang))))
    return out


def event_digest(e):
    """Same 12-byte particle digest as signs.read_lhe, independent of the run header."""
    key = blake2b(digest_size=12)
    for p in e['parts']:
        fields = [str(p['id']), str(p['st'])] + [f'{x:.9e}' for x in p['p']]
        key.update(' '.join(fields).encode())
    return key.hexdigest()


def emission_replay(path, events, limit):
    """Require the exact order, particles and class of the replayed physics points."""
    with Path(path).open() as f:
        rows = []
        for idx, rec in enumerate(csv.DictReader(f)):
            if limit is not None and idx == limit:
                break
            if idx >= len(events) or int(rec['ievt']) != idx:
                raise ValueError(f'unexpected replay event {idx}')
            e = events[idx]
            if (rec['digest'] != event_digest(e) or int(rec['kind']) != e['dr3']
                    or float(rec['isorh']) != e['isorh'] or e['dr3'] not in (0, 1, 2)):
                raise ValueError(f'wrong replay input at event {idx}')
            data = {k: float(rec[k]) for k in ('i', 'j', 'ceiling', 'selected', 'regenerated',
                                               'shifted', 'momentum_error')}
            if not all(math.isfinite(x) for x in data.values()):
                raise ValueError(f'non-finite replay values at event {idx}')
            rows.append(data)
    if len(rows) != len(events):
        raise ValueError(f'incomplete replay: {len(rows)} / {len(events)}')
    return rows


def audit(path, q0=None, nborn=None, limit=None, mass_replay=None):
    gen = events(path)
    head, _ = next(gen)
    run, contract, mc = parse_header(head)
    ordering = int(run.get('deltar_ordering', 0))
    if ordering not in (0, 1, 2):
        raise ValueError(f'unknown deltar_ordering {ordering}')
    start = run.get('deltar_shower_start')
    if run.get('deltar_mode') == '3' and start != '0':
        raise ValueError('lhe_audit.py is for deltar_shower_start = 0, but the run card of %s has %s. '
                         'Events of a version without this setting have the start of the value 0: '
                         'audit a copy with the line "0 = deltar_shower_start" in the run card.'
                         % (path, 'no line for it' if start is None else 'the value ' + start))
    rows = []
    for n, (_, e) in enumerate(gen):
        if limit is not None and n >= limit:
            break
        rows.append(e)
    replay = emission_replay(mass_replay, rows, limit) if mass_replay is not None else None
    if q0 is None and run.get('deltar_qcut'):
        q0 = fdouble(run['deltar_qcut'])
    q0_src = 'header deltar_qcut' if q0 is not None else None
    s0q = {e['dr3_scale'] for e in rows if e['dr3'] == 0}
    if q0 is None and s0q:
        q0, q0_src = min(s0q), 'S0 events (smallest ceiling)'
    ncol = lambda e: sum(1 for q in e['parts'] if q['st'] == 1 and q['m1'] in (1, 2)
                         and colour_type(q['id']) != 1)
    if nborn is None:
        b = contract.get('born_coloured_partons')
        if b is not None and int(b) >= 0:
            nborn, nb_src = int(b), 'contract'
        else:
            sm = {ncol(e) for e in rows if e['isorh'] == 1}
            hm = {ncol(e) - 1 for e in rows if e['isorh'] == 2}
            if len(sm) == 1:
                nborn, nb_src = sm.pop(), 'S events'
            elif len(hm) == 1:
                nborn, nb_src = hm.pop(), 'H events minus one'
            else:
                nb_src = 'undetermined'
    else:
        nb_src = 'argument'
    mass = {f: max(HEAVY_MIN[f], mc.get(f, HEAVY_MIN[f])) for f in (4, 5)}
    mode3 = any(e['dr3'] >= 0 for e in rows)
    # Ordinary MC@NLO supplies a single positive SCALUP. Keep requiring
    # directed scales when Delta is on or when the header is ambiguous.
    delta_flags = [s['mcatnlo_delta'].lower().strip('.')
                   for s in (run, contract) if 'mcatnlo_delta' in s]
    ordinary = (not mode3 and run.get('deltar_mode', '0') == '0' and bool(delta_flags)
                and all(v in ('f', 'false', '0') for v in delta_flags))
    ebeam = []
    for k in ('ebeam1', 'ebeam2'):
        try:
            ebeam.append(fdouble(run[k]))
        except (KeyError, ValueError):
            ebeam.append(None)
    out = []
    for idx, e in enumerate(rows):
        r = dict(ievt=idx, weight=e['weight'], isorh=e['isorh'], dr3=e['dr3'],
                 scalup=e['scalup'], q=e['dr3_scale'])
        cls = {0: 'S0', 1: 'W', 2: 'F'}.get(e['dr3']) if e['dr3'] >= 0 else \
            {1: 'S', 2: 'H'}.get(e['isorh'], '?')
        r['cls'] = cls
        per, proc = pythia_scales(e)
        if ordinary and proc < 0:
            proc = e['scalup']
        r['proc_scale'] = proc
        # Ceiling: DR3 in mode 3; else SCALUP, or Pythia's process scale
        # from the directed scales when SCALUP <= 0 (MC@NLO H events).
        q = e['dr3_scale'] if e['dr3'] >= 0 else (
            e['scalup'] if e['scalup'] > 0 else (proc if proc > 0 else float('nan')))
        r['q'] = q
        flags = []
        if e['isorh'] not in (1, 2) or (mode3 and e['dr3'] < 0):
            flags.append('tag')      # untagged, or no DR3 field in a mode 3 file
        if e['dr3'] >= 0:
            if (e['dr3'] == 0) != (e['isorh'] == 1):
                flags.append('tag')
            if not q > 0.:
                flags.append('tag')
        nc = ncol(e)
        r['ncol'] = nc
        if nborn is not None:
            want = nborn if cls in ('S0', 'S') else nborn + 1
            if nc != want:
                flags.append('mult')
        if e['dr3'] >= 0 and q > 0.:
            r['scalup_rel'] = e['scalup'] / q - 1.
            if abs(r['scalup_rel']) > 10 * REL_DIGITS:
                flags.append('scalup')
            if q0 is not None:
                if q < q0 * (1. - 1e-12):
                    flags.append('q0')
                if cls == 'S0':
                    fl = shower_floor(e['parts'], mass)
                    r['s0_floor'] = fl
                    if abs(q / q0 - 1.) <= 1e-9:
                        r['s0_rule'] = 'q0'
                    elif fl > q0 and abs(q / fl - 1.) <= 1e-9:
                        r['s0_rule'] = 'floor'
                    else:
                        r['s0_rule'] = 'other'
                    if fl == 0. and r['s0_rule'] != 'q0':
                        flags.append('q0')
        vals = [v for k, v in e['scales'].items() if k.startswith('scalup_')]
        r['n_scales'] = len(vals)
        if ordinary:
            if not (math.isfinite(e['scalup']) and e['scalup'] > 0.):
                flags.append('scalup')
        elif not e['has_scales'] or not vals:
            flags.append('noscales')
        if any(not v > 0. for v in vals):
            flags.append('scales_nonpositive')
        if vals and q > 0.:
            r['scales_max_rel'] = max(vals) / q - 1.
            r['scales_min_rel'] = min(vals) / q - 1.
            r['n_tight'] = sum(1 for v in vals if v < q * (1. - 10 * REL_DIGITS))
            # A native H with SCALUP=-1 has per-dipole scales only.
            # A gluon can carry two, and its lower one sets the particle
            # start. The largest particle start can thus be below one
            # of the individual dipole scales. Keep the excess in the
            # ledger but only compare with an actual common ceiling.
            explicit = e['dr3'] >= 0 or e['scalup'] > 0.
            if explicit and r['scales_max_rel'] > 10 * REL_DIGITS:
                flags.append('scales')
        if q > 0. and proc > q * (1. + 10 * REL_DIGITS):
            flags.append('proc_scale')
        bad = check_colour(e['parts'])
        if bad:
            flags.append('colour')
            r['colour'] = ';'.join(bad)
        pin = [sum(p['p'][k] for p in e['parts'] if p['st'] == -1) for k in range(4)]
        pout = [sum(p['p'][k] for p in e['parts'] if p['st'] == 1) for k in range(4)]
        r['p_imbalance'] = max(abs(pin[k] - pout[k]) for k in range(4)) / max(pin[3], 1.)
        if r['p_imbalance'] > 1e-6:
            flags.append('momentum')
        inc = [p for p in e['parts'] if p['st'] == -1]
        if len(inc) != 2 or any(abs(p['id']) not in (1, 2, 3, 4, 5, 21) for p in inc):
            flags.append('beam')
        else:
            for p in inc:
                px, py, pz, en = p['p']
                side = 0 if pz > 0. else 1
                if abs(px) + abs(py) > 1e-6 * en or not en > 0. or \
                        (ebeam[side] and en > ebeam[side] * (1. + 1e-9)):
                    flags.append('beam')
            # Pythia (LesHouches:matchInOut) rebuilds the incoming partons
            # from the final state: E +- pz of the final state must fit.
            for side, sign in ((0, 1.), (1, -1.)):
                if ebeam[side] and 0.5 * (pout[3] + sign * pout[2]) > ebeam[side] * (1. + 1e-6):
                    flags.append('beam')
        # Heavy incoming legs (Pythia start scale of that leg).
        heavy = []
        for i, p in enumerate(e['parts'], 1):
            if p['st'] != -1 or abs(p['id']) not in (4, 5):
                continue
            f = abs(p['id'])
            t = min(per.get(i, proc), proc) if proc > 0. else per.get(i, float('nan'))
            m2 = mass[f] ** 2
            reg = ('frozen' if t * t < HEAVY_EVOL * m2 else
                   'floor' if abs(t * t / (HEAVY_THRESHOLD * m2) - 1.) <= 1e-6 else
                   'compressed' if t * t < HEAVY_THRESHOLD * m2 else 'regular')
            leg = '%s:%s' % ('c' if f == 4 else 'b', reg)
            heavy.append(leg)
            r['heavy_' + ('a' if p['p'][2] > 0. else 'b')] = leg
        r['heavy'] = '|'.join(heavy)
        # MG7 resolution of the explicit emission.
        if cls in ('W', 'F') and q > 0. and q0 is not None:
            cand = resolution_candidates(e, ordering, cls)
            best = None
            for kind, i, j, qq in cand:
                d = abs(max(q0, qq) / q - 1.)
                if best is None or d < best[0]:
                    best = (d, kind, i, j, qq)
            # The DR3 scale is defined BEFORE putting the external partons
            # on their shower masses. The optional exact MINT replay measures
            # both sides of that operation without changing any event record.
            if replay is not None:
                rec = replay[idx]
                mode = 'isr' if rec['j'] <= 2 else 'fsr'
                raw = rec['selected']
                after = rec['shifted']
                if (min(raw, after) <= 0 or abs(rec['ceiling']/q - 1.) > 1e-11
                        or abs(max(q0, raw)/q - 1.) > 1e-11
                        or abs(rec['regenerated'] - raw) > 1e-10*max(raw, 1.)
                        or not 0. <= rec['momentum_error'] <= 1e-10):
                    flags.append('replay')
                r['raw_resol_q'] = raw
                r['mass_shift'] = after/max(raw, 1e-100) - 1.
                r['without_replay_rel'] = best[0] if best else None
                best = min(((abs(qq/max(after, 1e-100) - 1.), kind, i, j, qq)
                            for kind, i, j, qq in cand if kind == mode), default=None)
            if best:
                r['resol_rel'] = best[0]
                r['resol_kind'] = best[1]
                r['resol_q'] = best[4]
                if best[0] > 1e-4:
                    flags.append('resol')
                if best[1] == 'isr':
                    inc = [p['p'] for p in e['parts'] if p['st'] == -1]
                    pc = e['parts'][best[2] - 1]['p']
                    ev = [isr_pt_evol(inc[0], inc[1], pc), isr_pt_evol(inc[1], inc[0], pc)]
                    # For kT starts the ceiling need not identify the beam.
                    inferred = ordering == 1 or (ordering == 2 and cls == 'W')
                    r['isr_ptevol_over_q'] = (ev[best[3]-1] if inferred else min(ev)) / q
            else:
                flags.append('resol')
        r['flags'] = ' '.join(sorted(set(flags)))
        out.append(r)
    meta = dict(path=str(path), n_events=len(rows), q0=q0, q0_source=q0_src,
                n_born=nborn, n_born_source=nb_src, masses_c_b=mass,
                mass_replay=str(mass_replay) if replay is not None else None,
                deltar_mode=run.get('deltar_mode'), deltar_ordering=ordering,
                mcatnlo_delta=run.get('mcatnlo_delta'),
                parton_shower=run.get('parton_shower'), ickkw=run.get('ickkw'),
                born_spreading=run.get('born_spreading'),
                contract_born_coloured_partons=contract.get('born_coloured_partons'),
                contract_npnlo=contract.get('npnlo_attribute'),
                event_norm=run.get('event_norm', 'average'))
    return meta, out


def quantiles(v, qs=(0., .5, .9, .99, 1.)):
    v = sorted(x for x in v if x == x)
    if not v:
        return []
    return [v[min(len(v) - 1, int(round(p * (len(v) - 1))))] for p in qs]


def summarise(meta, rows):
    s = dict(meta=meta, classes={})
    tot_abs = sum(abs(r['weight']) for r in rows) or 1.
    for cls in CLASSES:
        rr = [r for r in rows if r['cls'] == cls]
        if not rr:
            continue
        fl = Counter(f for r in rr for f in r['flags'].split())
        hv = Counter(h for r in rr for h in r['heavy'].split('|') if h)
        c = dict(n=len(rr), sum_w=sum(r['weight'] for r in rr),
                 sum_abs_w=sum(abs(r['weight']) for r in rr),
                 n_neg=sum(1 for r in rr if r['weight'] < 0),
                 abs_fraction=sum(abs(r['weight']) for r in rr) / tot_abs,
                 flags=dict(fl), heavy_legs=dict(hv),
                 q_quantiles=quantiles([r['q'] for r in rr]),
                 scalup_rel_maxabs=max((abs(r.get('scalup_rel', 0.)) for r in rr), default=0.),
                 scales_max_rel_max=max((r.get('scales_max_rel', -1.) for r in rr), default=None),
                 n_with_tight_directed=sum(1 for r in rr if r.get('n_tight', 0) > 0),
                 mass_shift=quantiles([r['mass_shift'] for r in rr if 'mass_shift' in r]),
                 n_post_mass_discrepancies=sum((r.get('without_replay_rel') or 0.) > 1e-4 for r in rr),
                 resol_kinds=dict(Counter(r.get('resol_kind', '-') for r in rr)),
                 s0_rules=dict(Counter('%s:%s' % ('heavy' if r.get('s0_floor') else 'light',
                                                  r['s0_rule'])
                                       for r in rr if 's0_rule' in r)),
                 resol_rel_max=max((r.get('resol_rel', 0.) for r in rr), default=0.),
                 isr_ptevol_over_q=quantiles([r.get('isr_ptevol_over_q', float('nan')) for r in rr]))
        s['classes'][cls] = c
    s['total'] = dict(n=len(rows), sum_w=sum(r['weight'] for r in rows),
                      n_neg=sum(1 for r in rows if r['weight'] < 0),
                      n_flagged=sum(1 for r in rows if r['flags']))
    return s


COLUMNS = ['ievt', 'cls', 'isorh', 'dr3', 'weight', 'q', 'scalup', 'scalup_rel', 'n_scales',
           'scales_max_rel', 'scales_min_rel', 'n_tight', 'proc_scale', 'ncol', 'heavy',
           'heavy_a', 'heavy_b', 's0_floor', 's0_rule',
           'resol_kind', 'resol_q', 'resol_rel', 'isr_ptevol_over_q', 'p_imbalance',
           'raw_resol_q', 'mass_shift', 'without_replay_rel', 'colour', 'flags']


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lhe', type=Path, help='LHE file (.lhe or .lhe.gz), read only')
    ap.add_argument('--out', type=Path, required=True, help='output prefix')
    ap.add_argument('--q0', type=float, help='override q0 (default: header or S0 events)')
    ap.add_argument('--n-born', type=int, help='override the Born coloured multiplicity')
    ap.add_argument('--mass-replay', type=Path, help='selected.csv from mass_replay.py')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--strict', action='store_true', help='exit 1 if any event is flagged')
    a = ap.parse_args()
    meta, rows = audit(a.lhe, a.q0, a.n_born, a.limit, a.mass_replay)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(a.out) + '.lhe_audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    s = summarise(meta, rows)
    Path(str(a.out) + '.lhe_audit.json').write_text(json.dumps(s, indent=1, default=str))
    print('LHE_AUDIT', a.lhe, 'events', len(rows), 'flagged', s['total']['n_flagged'],
          'q0', meta['q0'], 'n_born', meta['n_born'], '(%s)' % meta['n_born_source'])
    for cls, c in s['classes'].items():
        print('  %-2s n=%d neg=%d flags=%s heavy=%s resol=%s' %
              (cls, c['n'], c['n_neg'], c['flags'], c['heavy_legs'], c['resol_kinds']))
    if a.strict and s['total']['n_flagged']:
        sys.exit(1)


if __name__ == '__main__':
    main()
