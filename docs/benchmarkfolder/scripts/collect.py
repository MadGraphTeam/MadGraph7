#!/usr/bin/env python3
"""Collect the campaign results into data/*.json for benchmark.typ.

    python3 scripts/collect.py --validation VALIDATE.json \\
        --timing DIR_WITH_TIMING_JSONS --reducers REDUCERS.json \\
        --git REVISION

Each option writes its data/*.json only; meta.json is always rewritten
(--git, --date). --loop-induced research/loop_induced/data and --decays
research/onium_decay/data read the results of those research folders.

validation: the output of tools/onia_loop_validate.py (all cases);
validation-extra: runs of tools/onia_loop_validate.py with an unpinned TIRust
          build (--tirust, --tirust-label), listed after the pinned row of the
          same case;
timing: the *.json reports of tools/onia_loop_timing.py;
reducers: the output of tools/onia_loop_validate.py run with several
          reduction libraries (--libs 9 3 8 6 7 1).
"""

import argparse
import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')


def current_references():
    """{case: (reference, tolerance)} of tools/onia_loop_validate.py: the
    deviations of every record, older ones included, are recomputed against
    them (the e+ e- references were truncated literature values before
    2026-12-03)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
                                    'tools'))
    try:
        import onia_loop_validate as olv
    except Exception:
        return {}
    return dict((n, (tuple(c['ref']), c.get('tolerance', 1e-8)))
                for n, c in olv.ALL_CASES.items() if c.get('ref'))

# Typst math labels of the cases (spectroscopic notation ^(2S+1)L_J^([c]))
LABELS = {
    'aa_etac': r'gamma gamma -> eta_c thin [""^1 S_0^((1))]',
    'ee_jpsi': r'e^+ e^- -> J\/psi thin [""^3 S_1^((1))]',
    'gg_etac1': r'g g -> eta_c thin [""^1 S_0^((1))]',
    'gg_etac8': r'g g -> c overline(c) thin [""^1 S_0^((8))]',
    'uu_psi8': r'u overline(u) -> c overline(c) thin [""^3 S_1^((8))]',
    'uu_ps': r'u overline(u) -> "Ps" thin [""^3 S_1^((1))]',
    'ee_etac_a': r'e^+ e^- -> eta_c gamma',
    'ee_psi_etac': r'e^+ e^- -> J\/psi thin eta_c',
    'gg_psi_g': r'g g -> J\/psi thin g',
    'gg_etac8_g': r'g g -> c overline(c) thin [""^1 S_0^((8))] thin g',
    'gg_psi8_g': r'g g -> c overline(c) thin [""^3 S_1^((8))] thin g',
}


REFSHORT = {
    'aa_etac': 'Barbieri et al.',
    'ee_jpsi': 'Barbieri et al., Celmaster',
    'gg_etac1': 'Petrelli et al. (125)',
    'gg_etac8': 'Petrelli et al. (128)',
    'uu_psi8': 'Petrelli et al. (133) + heavy-quark bubbles',
    'uu_ps': 'Drell–Yan vertex',
    'ee_etac_a': 'Sang, Chen (C.1), full precision',
    'ee_psi_etac': 'Gong, Wang (C.4), μ = 2m_c, full precision',
}

STATUS_LINES = [
    '*S-wave, one bound state* (singlet or octet, any $J$) with elementary particles: the '
    'analytic $2 -> 1$ and $e^+ e^-$ results reproduced to $10^(-8)$ or MadLoop\'s accuracy '
    'estimate at 100 saved points each (@analytic); $2 -> 2$ poles as predicted, finite parts '
    'confirmed by the $v -> 0$ extrapolation of ordinary integrals (@twotwo).',
    '*TIRust in double precision*, stable points in every frame. The other libraries fail '
    'at threshold, not always detected by MadLoop\'s tests: their results are now reported '
    'unstable, and TIRust is the default chain (@reducers).',
    '*TIRust pin `e4f03f1`* with MadGraph\'s bridge v16 (since 2026-12-08, @pine4f; before '
    '`6ba4b53`, @pin6ba, and `1c130a81`): every point of @analytic and @tab:mg255 is stable on '
    'it, and the checks rerun on it reproduce their records. Two weak points, both flagged by '
    'MadLoop (code `4xx`): quadruple precision is refused at some points, which costs the default '
    'mode 0.6–1% of the $g g -> B_c^+ B_c^-$ points of an FKS run, and charmonium with a jet is '
    'refused at high energy. At 1 TeV this loses 57% of the $g g -> J\\/psi thin g$ points (none at '
    '500 GeV); $chi_(c 0)$ needs the 80-bit switch there.',
    '*Two bound states* ($e^+ e^- -> J\\/psi thin eta_c$): stable on the pin, within '
    '$6 dot 10^(-9)$ of Gong and Wang\'s $K_1$ at full precision, and equal to it to '
    '$1.5 dot 10^(-14)$ in quadruple precision ($b$, $t$ excluded from the loops); the old pin '
    'refused lanes there (@analytic).',
    '*QP rescue and threshold:* the old pin\'s binary128 path refused the threshold lanes, so '
    'such points were reported unstable, not wrong. The pins since rescue them (on `e4f03f1` '
    'nine of the 161 points of @tab:mg255), and `6ba4b53` served $g g -> J\\/psi thin g$ just '
    'above threshold in double precision (280 points at 3.02–3.8 GeV; @pin6ba).',
    '*P-wave, one bound state* (@pwave): on the pin `e4f03f1` at 100 points the $2 -> 1$ '
    'literature values reproduced to $10^(-10)$ (the 8-digit $gamma g$ values to their '
    'precision), the poles as predicted with the $P -> S$ term '
    'of the soft current, also for $u overline(u) -> chi_(c 0) g$ and $g u -> chi_(c 0) u$.',
    '*An S-wave and a P-wave state* ($e^+ e^- -> J\\/psi thin chi_(c J)$, @sp): with TIRust '
    '08cca00 (its PRs now pinned) the poles vanish as predicted, and the angular average of the '
    'finite part reproduces the closed form of Wang, Ma and Chao to $10^(-7)$ in double '
    'precision and $10^(-15)$ in quadruple precision ($b$, $t$ excluded from the loops; as heavy '
    'quarks at 10–100 TeV they left a floor of $10^(-7)$, @tab:qpfloor).',
    '*S-wave onium + jet against MG5 2.5.5* (@mg255): every point stable on the pin, within '
    '$9.3 dot 10^(-9)$ of the reference ($b$, $t$ excluded from the loops), also at the '
    'near-threshold points the old pin `1c130a81` refused (up to $3.4 dot 10^(-7)$ there on '
    '`6ba4b53`). With the $b$, $t$ at $10^4$ GeV, the earlier setup, the old '
    'pin was within $2.3 dot 10^(-6)$: their counterterm rounding.',
    '*Stability profiles* (@stability, after appendix C of arXiv:1604.01363), charmonium and '
    'bottomonium: S waves steep, apart from points the old pin refused (3% at 1 TeV) '
    'and a tail of true double-precision errors in 1–2% of the $J\\/psi$, $Upsilon$ points; the '
    'P-wave singlets lose digits in double precision at 1 TeV, not at 20 GeV, through TIRust\'s '
    'pentagons with a doubled line. TIRust 5025e12 (PR \\#56) with the bridge patch for its '
    'relation tiers and a binary64 gate (MadGraph7\\#528) fixes all three: no point of any '
    'process above $10^(-3)$, no S wave above $10^(-6)$, no rescue at 1 TeV, 18–49% more time '
    'for the P waves at 20 GeV (@stability). The P-wave octets '
    '$e^+ e^- -> Q overline(Q) thin [n^((8))] thin g$ stay below $10^(-4)$ even with 48958d1. '
    'On the former pin `6ba4b53` (@stability-pin) no point is refused and no S wave is at or above '
    '$10^(-3)$, but its bridge had neither the gate nor the relation tiers: the '
    '$J\\/psi$, $Upsilon$ tail stays (1.9% and 1.7% at 1 TeV), and the P-wave estimates are '
    'those of 48958d1 and 370b632. The bridge v16 of the pin `e4f03f1` has both, but this TIRust '
    'revision refuses many points of charmonium with a jet at 1 TeV, S waves included (@pine4f). The profiles on it '
    'are not finished.',
    '*80-bit switch for the P waves* (@ep): `#PWaveExtendedPrecision` (off by default) '
    'computes the double-precision passes in extended precision. At 1 TeV it gains about three '
    'digits ($u overline(u) -> chi_(c 0) thin g$: $2 dot 10^(-8)$ worst instead of '
    '$3 dot 10^(-5)$) for 5 to 6 times the time. MadGraph\'s TIRust has what it needs since the '
    'pin `e4f03f1`, where it also serves the points refused without it (@pine4f).',
    '*Two P-wave bound states* (@twopw): the predicted poles include the dipole-dipole exchange '
    'of He, Kniehl and Wang, whose eq. (5) the derivation reproduces (up to a factor 4 and two '
    '$J = 1$ misprints there). With TIRust 4f1b06c (TIRust main, now in the pin) the computed '
    'poles are as predicted: $e^+ e^- -> chi_(c 0) thin h_c$ to $10^(-10)$, '
    '$g g -> chi_(c 0) thin chi_(c 0)$ to $10^(-8)$ up to 20 GeV, also in quadruple precision. '
    'With da7902b (TIRust PR \\#71, now in the pin) they are too for the other colour assignments and unequal '
    'flavours (@twopw16): two octets with a jet to $4 dot 10^(-11)$, a singlet with an octet to '
    '$3 dot 10^(-12)$ at 8 GeV, $g g -> chi_(c 1) thin chi_(b 0)$ to $10^(-12)$, whose Born is '
    'the tree output\'s bit for bit. '
    'The finite part of $e^+ e^- -> chi_(c 0) thin h_c$ equals finite differences of the virtual '
    'away from threshold to $10^(-7)$, every loop group included (@fd2). '
    '`ONIA_NRQCD_CT` gives the MS-bar counterterm of the exchange. The poles are those of eq. (B.2) '
    'of the two-P-wave manuscript (@appb): its table 2 to all seven digits, each of its terms '
    'tested; for unequal constituent masses ($B_c$) the virtual has no self-like pole, as eq. (B.2) '
    'says; `ONIA_IR_POLES` now has none either (it kept the self term and LDME '
    'counterterm of arXiv:2402.19221, off by up to 90% for a $B_c$ octet).',
    '*Decays of bound states* (@decays): S and P waves, singlets and octets, and a P wave into '
    'a P wave. The textbook corrections of $eta_c$, $J\\/psi$, $chi_(c 0)$, $chi_(c 2)$ at rest '
    'and boosted; He and Huang\'s $H -> l^+ l^- gamma$ widths, LO to every digit (their photon '
    'cut read as $m_(12) < m_H - E_"cut"$) and NLO within their rounding with one $alpha_s$ per '
    'state; the octets equal to their time-reversed productions to $10^(-12)$; the poles as '
    'predicted, with the $P -> S$ and dipole-dipole terms of P-wave decays.',
    '*Loop-induced processes* (@li, `[sqrvirt=QCD]`): S waves, a P wave and two P waves, at rest '
    'and boosted, in both loop directions and in quadruple precision to $10^(-12)$; '
    '$g g -> J\\/psi thin Upsilon$ agrees with HELAC-Onia within MadLoop\'s estimate (quadruple '
    'precision to $10^(-12)$); the P waves agree with finite differences to $10^(-8)$ at the best '
    'step; with two '
    'P waves the dipole-dipole pole, and the $P -> S$ terms of octets, are as predicted to '
    '$10^(-10)$, and `ONIA_NRQCD_CT` (added by `SLOOPMATRIX` with an option) cancels them.',
    '*Every example on TIRust da7902b* with the bridge patch v16 (@v16all): every point the '
    'old pin refused is served and stable, and the other results reproduce their records. '
    'With $b$ and $t$ excluded from the loops (now the setup of @tab:mg255), the 2.5.5 comparison '
    'agrees at every point, to $4 dot 10^(-10)$ in quadruple and $1.4 dot 10^(-8)$ in double '
    'precision; with the $10^4$ GeV quarks their counterterm rounding leaves up to '
    '$1.5 dot 10^(-5)$ at a 0.9 MeV jet, even in quadruple precision. The stability profiles on '
    'da7902b equal those of 5025e12 and of the 80-bit switch on d17085a (@stability-v16), and so '
    'do the 80-bit accuracy and cost (@ep).',
    '*MadLoop speed* (@perf): `-O2` builds, tabulated colour contraction and hoisted IEEE '
    'checks, faster on every benchmark process. The final campaign (2026-12-03, `9b466c0e3b`, '
    '15 pairs, pinned cores, on the former pin `6ba4b53`) gives upper 95% bounds of 0.66–0.89. '
    'The ordinary processes are bit-identical, the two bound-state ones agree to '
    '$2.6 dot 10^(-15)$. Unit tests and IOTests against the baseline: no failure the baseline does not '
    'have, except one sealed TIRust fixture, repaired on 2026-12-08 (`a323f009f6`).',
]
OPEN_ITEMS = [
    '*A gluon across a photon* (@gxw): MadLoop keeps the loops with a gluon across a $W$, $Z$, photon or '
    'Higgs boson for bound states, but not those with a photon if they have infrared poles of QED, e.g. in '
    '$b overline(b) -> chi_(c 0) thin g$ through a photon. The virtual is then incomplete, and `generate` warns.',
    '*Quadruple precision on the pin `e4f03f1`* (@pine4f): TIRust refuses some '
    'integrals of S waves and of $e^+ e^- -> chi_(c 0) thin h_c$; MadLoop flags the '
    'point (code 420). In an FKS run of `onia_fks` this loses 0.6–1% of the '
    '$g g -> B_c^+ B_c^-$ points, and 37% of $g g -> t overline(t)[""^3 S_1^((8))] thin g$ at 2.2–3.4 TeV '
    'with $p_T$ of 0.5–10 GeV. TIRust\'s developers are preparing a fix; some $B_c$ integrals are expected to stay refused, '
    'and for $chi_(c 0) thin h_c$ it is not known. Then the affected points are to be rerun.',
    '*S wave with a jet at high energy on `e4f03f1`* (@pine4f): 5732 of 10000 points of '
    '$g g -> eta_c thin g$ and of $g g -> J\\/psi thin g$ at 1 TeV are refused in double precision, and '
    'the quadruple-precision rescue does not serve them. MadLoop flags them (code 420). `6ba4b53` '
    'refused none. TIRust has the traces; any FKS run that reaches these energies is affected.',
    '*$chi_(c 0)$ with a jet at high energy on `e4f03f1`* (@pine4f): without '
    '`#PWaveExtendedPrecision`, 1154 of 2000 $u overline(u) -> chi_(c 0) thin g$ points and 1212 of '
    '2000 $g g -> chi_(c 0) thin g$ points at 1 TeV are refused; with it no $u overline(u)$ point '
    'is. The same TIRust fix is awaited. The FKS outputs of `onia_fks` have no such switch.',
    '*Not rerun on `e4f03f1` yet:* the stability profiles (@stability), to show what the binary64 '
    'gate and the relation tiers, now in MadGraph\'s bridge, do to the $J\\/psi$, $Upsilon$ tail '
    'and the P waves; they are running. The finite differences of @tab:fd2 and the paired timing '
    '(@perf) were not repeated either.',
    '*FKS integration* on `onia_fks` (its `BinothLHA` can call this virtual, decays '
    'included). The bound-state loop outputs have no Python (f2py) wrapper: `check_sa` and the '
    'points driver of `tools/onia_loop_check.py` only.',
    '*Two P-wave bound states:* MadGraph\'s bridge serves two dotted propagators since '
    '`6ba4b53`, and the rank-7 pentagons of a process with a jet since `e4f03f1`. A '
    'quadruple-precision pass of $g g -> chi_(c 0) thin chi_(c 0)$ takes about 75 '
    'minutes, nearly all in MadLoop\'s binary128 numerator. No one-loop finite part is '
    'published to compare with (@twopw).',
    '*MadLoop speed, not yet applied:* rank-limited clearing of the DP updaters\' output '
    '(it breaks tests that pin full clearing) and the opt-in `-march` builds of the audit.',
]
BASELINE = '5c5b573794'
DECISIONS = [
    '*Base:* `onia_loop` from `main` (frozen performance baseline `5c5b573794`); '
    '`onia_fks` is read for its constants and pole formulas only.',
    '*Scheme:* MadLoop-native: \'t Hooft–Veltman, 4-dimensional external projectors, '
    'Coulomb term dropped at $v = 0$ (part of the LDME), on-shell $m_Q$ and $Z_2$, '
    '$overline("MS")$ $alpha_s$ with $n_l$ light flavours.',
    '*Timing:* on this host, paired alternating runs; accepted when the upper 95% bound of '
    'candidate ÷ baseline is at most 1.05 for every benchmark process, results identical.',
    '*TIRust:* extensions and the pin belong to the TIRust development session; none is '
    'made here (requests and reproducers in `research/`). The pin `6ba4b53` was its MadGraph7 '
    'PR \\#557, taken onto `onia_loop` with the approval of TIRust\'s owner. The vendor files and '
    'the installer of `e4f03f1` (2026-12-08) are from the same PR; the bridge v16 is a patch of '
    'the TIRust session (`d94fb2ec7c`).',
]


def commits(base):
    """[sha, subject] of the commits of the branch since `base`, oldest first.

    First parent only: the commits of a merged branch (onia_decay) appear as
    their merge commit, not as onia_loop's own."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    out = subprocess.run(['git', 'log', '--first-parent', '--reverse', '--format=%h|%s',
                          '%s..HEAD' % base],
                         cwd=root, capture_output=True, text=True).stdout
    return [line.split('|', 1) for line in out.splitlines() if '|' in line]


PERF_NOTE = ('*Where the time goes* (`research/perf_audit.md`, $g g -> t overline(t) g$ with Ninja, '
             'before these changes): the loop-numerator updaters (`UPDATE_WL` and the DP-terminal '
             'updaters) 45% of the time, the counterterm colour loop 16%, the HELAS routines 8%, '
             'the IEEE mode queries of the private updaters 3%. In the audit\'s full stack (these '
             'five changes and C) the colour loop takes 2% and the IEEE queries 0.2%. Not applied: '
             'C, the rank-limited clearing of the updaters\' output (identical results, but it '
             'breaks tests that pin full clearing), and the opt-in `-march` builds.')


def failed_records(cases):
    """tools/onia_loop_validate.py records a case that failed as a whole
    (no 'source', no libraries): report and skip it."""
    ok = []
    for c in cases:
        if 'source' not in c or not c.get('libs'):
            print('WARNING: case %s failed in the campaign: %s'
                  % (c.get('name'), c.get('status', 'failed')))
        else:
            ok.append(c)
    return ok


def summarize_validation(cases):
    refs = current_references()
    out = []
    for c in failed_records(cases):
        entry = dict(name=c['name'], label=LABELS.get(c['name'], '"%s"' % c['name']),
                     process=c['process'], source=c['source'], reference=c['reference'],
                     ref_short=REFSHORT.get(c['name'], ''),
                     energy=c.get('energy'), mu=c.get('mu'))
        # the production reducer (TIRust); the others are in reducers.json
        lib = '9' if '9' in c['libs'] else sorted(c['libs'])[0]
        r = c['libs'][lib]
        if r.get('status') != 'ok':
            entry['status'] = r.get('status')
        else:
            pts = r['points']
            entry.update(lib=lib, npoints=len(pts), status='ok',
                         finite=statistics.median(p['finite_norm'] for p in pts),
                         single=statistics.median(p['single_norm'] for p in pts),
                         double=statistics.median(p['double_norm'] for p in pts),
                         max_deviation=r.get('max_deviation'),
                         max_pole_deviation=r.get('max_pole_deviation'),
                         stable=r.get('stable_points'),
                         time_ms=1e3 * statistics.median(p['time'] for p in pts),
                         accuracy=max(p['accuracy'] for p in pts),
                         return_codes=sorted(set(p['ret_code'] for p in pts)))
            if c['name'] in refs:
                ref, tol = refs[c['name']]
                entry.update(reference=list(ref), tolerance=tol, max_deviation=max(
                    max(abs(p['finite_norm'] - ref[0]) / max(abs(ref[0]), 1.),
                        abs(p['single_norm'] - ref[1]), abs(p['double_norm'] - ref[2]))
                    for p in pts))
            if c.get('revision'):
                entry['revision'] = c['revision']
        if 'relmom' in c:
            rm = c['relmom']
            entry['relmom'] = dict((lib, dict(intercept=x['intercept'], v0=x['v0'],
                                              relative=x['relative_difference'],
                                              coulomb=x['free_coulomb'],
                                              expected=x['expected_coulomb']))
                                   for lib, x in rm['libs'].items())
            entry['velocities'] = rm['velocities']
            if '9' in rm['libs'] and '7' in rm['libs']:
                # TIRust and COLLIER on the ordinary integrals at v > 0
                entry['relmom_libs_agree'] = max(
                    abs(a - b) / max(abs(a), 1.) for a, b in
                    zip(rm['libs']['9']['finite'], rm['libs']['7']['finite']))
        if c.get('tirust'):
            entry['tirust'] = c['tirust']
            entry['ref_short'] += '; TIRust %s' % c['tirust']
        out.append(entry)
    return out


def merge_extra(rows, extra):
    """Insert the rows of unpinned TIRust builds after the pinned row of the
    same case."""
    out = list(rows)
    for e in extra:
        at = max([i for i, r in enumerate(out) if r['name'] == e['name']], default=len(out) - 1)
        out.insert(at + 1, e)
    return out


AGREE = 1e-6
MLSTABTHRES = 1e-3  # MadLoopParams.dat default


def point_deviation(p, ref):
    """Largest deviation of a point from the reference finite part (a number,
    or the TIRust point) and from the predicted poles."""
    fin = ref if not isinstance(ref, dict) else ref['finite_norm']
    return max(abs(p['finite_norm'] - fin) / max(abs(fin), 1.),
               abs(p['single_norm'] - p['predicted_single_norm']),
               abs(p['double_norm'] - p['predicted_double_norm']))


def summarize_reducers(cases):
    """Each library against the reference: the analytic c0 when there is one,
    else TIRust's value at the same point (validated in section 3). A library
    is 'ok' when every point agrees within AGREE; otherwise 'silent' when a
    wrong point is reported stable, 'guarded' when a wrong point passed
    MadLoop's own stability tests (accuracy below MLStabThres) and is reported
    unstable only by the bound-state guard of onia_loop.f (results of
    libraries other than TIRust), and 'flagged' when MadLoop's own tests
    caught every wrong point."""
    out = []
    for c in failed_records(cases):
        entry = dict(name=c['name'], label=LABELS.get(c['name'], '"%s"' % c['name']),
                     reference=c['reference'], libs={})
        tirust = c['libs'].get('9', {})
        if c['reference']:
            refs, against = None, 'analytic'
        elif tirust.get('status') == 'ok' and tirust['stable_points'] == len(tirust['points']):
            refs, against = tirust['points'], 'TIRust'
        else:
            refs, against = None, None
        entry['against'] = against
        for lib, r in c['libs'].items():
            if r.get('status') != 'ok':
                status = r.get('status', 'failed')
                entry['libs'][lib] = dict(status='timeout' if 'timed out' in status else 'failed')
                continue
            pts = r['points']
            if against is None:
                devs = [None for p in pts]
            elif refs is None:
                devs = [point_deviation(p, c['reference'][0]) for p in pts]
            else:
                devs = [point_deviation(p, q) for p, q in zip(pts, refs)]
            stable = [p['ret_code'] // 100 in (2, 3) for p in pts]
            passed = [0 <= p['accuracy'] < MLSTABTHRES for p in pts]
            wrong = [d is not None and d > AGREE for d in devs]
            state = ('unknown' if against is None else
                     'ok' if not any(wrong) else
                     'silent' if any(w and s for w, s in zip(wrong, stable)) else
                     'guarded' if any(w and q for w, q in zip(wrong, passed)) else 'flagged')
            entry['libs'][lib] = dict(
                status='ok', state=state,
                max_deviation=max(devs) if against else None,
                max_pole_deviation=r.get('max_pole_deviation'),
                stable=sum(stable), npoints=len(pts),
                return_codes=sorted(set(p['ret_code'] for p in pts)),
                time_ms=1e3 * statistics.median(p['time'] for p in pts))
        out.append(entry)
    return out


#------------------------------------------------------------------------------
# S-wave onium + jet against the MG5 2.5.5 onia outputs (research/mg255_swave)
#------------------------------------------------------------------------------
MG255 = [
    # case, label, m_Q, n_lq
    ('gg_etacg', r'g g -> eta_c thin g', 1.55, 3),
    ('gu_etacu', r'g u -> eta_c thin u', 1.55, 3),
    ('ug_etacu', r'u g -> eta_c thin u', 1.55, 3),
    ('uux_etacg', r'u overline(u) -> eta_c thin g', 1.55, 3),
    ('gg_jpsig', r'g g -> J\/psi thin g', 1.55, 3),
    ('gg_etabg', r'g g -> eta_b thin g', 4.75, 4),
    ('gu_etabu', r'g u -> eta_b thin u', 4.75, 4),
    ('ug_etabu', r'u g -> eta_b thin u', 4.75, 4),
    ('uux_etabg', r'u overline(u) -> eta_b thin g', 4.75, 4),
    ('gg_upsg', r'g g -> Upsilon thin g', 4.75, 4),
]


def summarize_mg255(folder):
    """Per case: the points MadLoop reports stable (return codes 1xx-3xx)
    against the 2.5.5 V0 (its direct evaluation, calcoption=3, when there is
    one; else its grid), the unstable points, the grid against the direct
    evaluation, and the lowest- and highest-energy stable points."""
    out = []
    for name, label, mq, nl in MG255:
        rows = json.load(open(os.path.join(folder, 'cmp_%s.json' % name)))
        opt = '3' if '3' in rows[0]['ref'] else sorted(rows[0]['ref'])[-1]
        stable = [r for r in rows if int(r['ml']['code']) // 100 in (1, 2, 3)]
        unstable = [r for r in rows if r not in stable]

        def rel(r, key='fin', o=opt):
            return abs(r['ml'][key] - r['ref'][o][key]) / abs(r['ref'][o][key])

        both = [r for r in rows if '1' in r['ref'] and '3' in r['ref']]
        stable.sort(key=lambda r: r['sqrts'])
        samples = []
        for r in (stable[0], stable[-1]):
            samples.append(dict(sqrts=r['sqrts'], ml_fin=r['ml']['fin'],
                                ref_fin=r['ref'][opt]['fin'], rel=rel(r),
                                ml_c1=r['ml']['c1'], ref_c1=r['ref'][opt]['c1'],
                                code=int(r['ml']['code']), accuracy=r['ml'].get('accuracy')))
        # MadLoop's accuracy estimate at the point of the largest deviation (records
        # made before 2026-11-27 have none)
        worst = max(stable, key=rel)
        out.append(dict(
            name=name, label=label, mq=mq, nl=nl,
            reference='direct' if opt == '3' else 'grid',
            npoints=len(rows), stable=len(stable),
            sqrts_min=stable[0]['sqrts'], sqrts_max=stable[-1]['sqrts'],
            max_fin=max(rel(r) for r in stable),
            fin_acc=worst['ml'].get('accuracy'),
            within_estimate=all(rel(r) <= max(1e-8, r['ml'].get('accuracy') or 0.) for r in stable),
            max_c1=max(abs(r['ml']['c1'] - r['ref'][opt]['c1']) for r in stable),
            max_c2=max(abs(r['ml']['c2'] - r['ref'][opt]['c2']) for r in stable),
            born_ratio=[min(r['ml']['born'] / r['ref'][opt]['born'] for r in stable),
                        max(r['ml']['born'] / r['ref'][opt]['born'] for r in stable)],
            unstable=len(unstable),
            unstable_sqrts_max=max(r['sqrts'] for r in unstable) if unstable else None,
            grid_vs_direct=max(abs(r['ref']['1']['fin'] - r['ref']['3']['fin'])
                               / abs(r['ref']['3']['fin']) for r in both) if both else None,
            samples=samples))
    return out


def summarize_mg255_pol(folder):
    """g g > Jpsi g per polarisation (pol_gg_jpsig.json, pol_jpsi.py): for
    T (J_z = +-1), L (J_z = 0) and their sum, the Born ratio, MadLoop with
    the pinned TIRust (CTModeRun -1) at the points it reports stable, and
    with TIRust 08edee3 in forced quadruple precision (CTModeRun 4) and in
    double precision (CTModeRun -1) at every point, against the direct
    evaluation of Jpsi_double_cs_NEW."""
    path = os.path.join(folder, 'pol_gg_jpsig.json')
    if not os.path.isfile(path):
        return None
    rows = json.load(open(path))
    out = []
    for pol in ('T', 'L', 'all'):
        def dev(key, pts, what='fin'):
            return max((abs(r['ml'][key][what] - r['ref'][pol][what])
                        / (abs(r['ref'][pol][what]) if what == 'fin' else 1.)) for r in pts)
        stable = [r for r in rows if r['ml']['%s_pin_-1' % pol]['code'] // 100 in (1, 2, 3)]
        out.append(dict(
            pol=pol, npoints=len(rows), stable=len(stable),
            born_ratio=[min(r['ml']['%s_pin_-1' % pol]['born'] / r['ref'][pol]['born'] for r in rows),
                        max(r['ml']['%s_pin_-1' % pol]['born'] / r['ref'][pol]['born'] for r in rows)],
            pin_fin=dev('%s_pin_-1' % pol, stable), pin_c1=dev('%s_pin_-1' % pol, stable, 'c1'),
            qp_fin=dev('%s_4_08edee3' % pol, rows), qp_c1=dev('%s_4_08edee3' % pol, rows, 'c1'),
            dp_fin=dev('%s_-1_08edee3' % pol, rows),
            dp_codes=sorted(set(r['ml']['%s_-1_08edee3' % pol]['code'] for r in rows)),
            ct_fin=dev('%s_-1_08edee3_ctacc' % pol, rows),
            ct_codes=sorted(set(r['ml']['%s_-1_08edee3_ctacc' % pol]['code'] for r in rows))))
    return out


#------------------------------------------------------------------------------
# P-wave bound states (research/pwave_fd: pw_check.py, ps_term.py)
#------------------------------------------------------------------------------
_CF, _CA = 4. / 3., 3.
_PI2, _LOG2 = math.pi ** 2, math.log(2.)


def _gg(b, c1):
    """c0, c1, c2 of g g -> onium at mu = M from Petrelli's B (B.5 of
    research/literature.md)."""
    return (2 * b - _CA * _PI2 / 3, c1, -2 * _CA)


PWAVE_21 = [
    # name, label, reference (c0, c1, c2), source, target of the finite part
    ('aa_chic0', r'gamma gamma -> chi_(c 0) thin [""^3 P_0^((1))]',
     (2 * _CF * (_PI2 / 4 - 7. / 3), 0., 0.), '1511.06288 (7): $2 C_F (pi^2\\/4 - 7\\/3)$', 1e-8),
    ('aa_chic2', r'gamma gamma -> chi_(c 2) thin [""^3 P_2^((1))]',
     (-8 * _CF, 0., 0.), '1511.06288 (8b): $-8 C_F$', 1e-8),
    ('gg_chic0', r'g g -> chi_(c 0) thin [""^3 P_0^((1))]',
     _gg(_CF * (-7. / 3 + _PI2 / 4) + _CA * (1. / 3 + 5 * _PI2 / 12), -9.),
     'Petrelli et al. (126)', 1e-8),
    ('gg_chic2', r'g g -> chi_(c 2) thin [""^3 P_2^((1))]',
     _gg(-4 * _CF + _CA * (1. / 3 + 5. / 3 * _LOG2 + _PI2 / 6), -9.),
     'Petrelli et al. (127)', 1e-8),
    ('gg_3p08', r'g g -> c overline(c) thin [""^3 P_0^((8))]',
     _gg(_CF * (-7. / 3 + _PI2 / 4) + _CA * (2. / 3 + 7 * _PI2 / 24), -12.),
     'recomputed (`onia_fks`); Petrelli (130) differs', 1e-8),
    ('gg_3p28', r'g g -> c overline(c) thin [""^3 P_2^((8))]',
     _gg(-4 * _CF + _CA * (11. / 12 + 4. / 3 * _LOG2 + 5 * _PI2 / 12), -12.),
     'recomputed (`onia_fks`); Petrelli (131) differs', 1e-8),
    ('ag_3p08', r'gamma g -> c overline(c) thin [""^3 P_0^((8))]',
     (3.3575140, -7.5, -3.), '2501.04188 $H^((1))$ (8 digits)', 1e-7),
    ('ag_3p28', r'gamma g -> c overline(c) thin [""^3 P_2^((8))]',
     (10.7171815, -7.5, -3.), '2501.04188 $H^((1))$ (8 digits)', 1e-7),
    ('gg_1p18', r'g g -> c overline(c) thin [""^1 P_1^((8))]',
     _gg(_CF * (_PI2 / 2 - 5 - 4 * _LOG2) + _CA * (1 + _LOG2 + _PI2 / 6), -18.),
     '`onia_fks` (CDR, Larin $gamma_5$)', 1e-8),
]
PWAVE_22 = [
    ('ee_3p08g', r'e^+ e^- -> c overline(c) thin [""^3 P_0^((8))] thin g'),
    ('ee_3p18g', r'e^+ e^- -> c overline(c) thin [""^3 P_1^((8))] thin g'),
    ('ee_3p28g', r'e^+ e^- -> c overline(c) thin [""^3 P_2^((8))] thin g'),
    ('ee_1p18g', r'e^+ e^- -> c overline(c) thin [""^1 P_1^((8))] thin g'),
    ('uu_chic0g', r'u overline(u) -> chi_(c 0) thin g'),
    ('gu_chic0u', r'g u -> chi_(c 0) thin u'),
    # TIRust 370b632 (PR #56): the doubled-gluon pentagons that 48958d1 refuses
    ('gg_chic0g', r'g g -> chi_(c 0) thin g'),
]


def summarize_pwave(folder):
    """The threshold values of the 2 -> 1 processes against the literature,
    and for every process the P -> S term of the pole prediction and the
    poles against the prediction (folder: pw_check_<case>.json and
    ps_term.json)."""
    terms = json.load(open(os.path.join(folder, 'ps_term.json')))

    def load(name):
        return json.load(open(os.path.join(folder, 'pw_check_%s.json' % name)))[name]

    def common(name, pts):
        t = terms[name]['ps_term']
        return dict(
            npoints=len(pts), stable=sum(1 for p in pts if p['ret_code'] // 100 in (1, 2, 3)),
            return_codes=sorted(set(p['ret_code'] for p in pts)),
            finite=statistics.median(p['finite_norm'] for p in pts),
            single=statistics.median(p['single_norm'] for p in pts),
            double=statistics.median(p['double_norm'] for p in pts),
            single_range=[min(p['single_norm'] for p in pts), max(p['single_norm'] for p in pts)],
            max_pole_deviation=max(max(abs(p['single_norm'] - p['predicted_single_norm']),
                                       abs(p['double_norm'] - p['predicted_double_norm']))
                                   for p in pts),
            ps_term=[min(t), max(t)], energy=terms[name]['energy'],
            accuracy=max(p['accuracy'] for p in pts))

    # the 2 -> 1 processes at the 100 saved points of tools/onia_loop_validate.py
    # (--cases pwave, TIRust of the pin), when present; else pw_check_<case>.json
    v21 = os.path.join(folder, 'validate_pwave21.json')
    new21 = dict((c['name'], c) for c in json.load(open(v21))) if os.path.isfile(v21) else {}
    two_one = []
    for name, label, ref, source, target in PWAVE_21:
        run = new21.get(name, {}).get('libs', {}).get('9', {})
        pts = run['points'] if run.get('status') == 'ok' else load(name)
        entry = dict(name=name, label=label, reference=list(ref), source=source,
                     target=target, **common(name, pts))
        if run.get('status') == 'ok':
            entry['revision'] = new21[name].get('revision')
        entry['max_deviation'] = max(
            max(abs(p['finite_norm'] - ref[0]) / max(abs(ref[0]), 1.),
                abs(p['single_norm'] - ref[1]), abs(p['double_norm'] - ref[2])) for p in pts)
        two_one.append(entry)
    two_two = [dict(name=name, label=label, **common(name, load(name)))
               for name, label in PWAVE_22]
    return dict(two_one=two_one, two_two=two_two, sp=summarize_psi_chic(folder),
                sp_exact=summarize_psi_chic(folder, 'psi_chic_exact_%d.json'),
                qp_floor=summarize_qp_floor(folder))


FD2_LABELS = {
    'e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]': r'e^+ e^- -> chi_(c 0) thin h_c',
    'g g > chic0(1|3P01) chic0(1|3P01) [virt=QCD]': r'g g -> chi_(c 0) thin chi_(c 0)',
}


def summarize_two_pwave(folder):
    """Two P-wave bound states (data/raw/two_pwave): the comparison of the
    Phase 0 derivation with He, Kniehl and Wang (hkw_phase0.json), and the
    computed poles of e+ e- -> chic0 hc (ee_dp.json, ee_qp.json) and
    g g -> chic0 chic0 (gg_dp_*.json, gg_qp_*.json; qp_check.py and
    qp_point.py records) against ONIA_IR_POLES."""
    hkw = json.load(open(os.path.join(folder, 'hkw_phase0.json')))
    eq5 = []
    for p in hkw['eq5_points']:
        s3 = dict(p['sigma3_ratio'])
        s3['1'] = p['sigma3_J1_T_over_r2_ratio'][0] if p['sigma3_J1_T_over_r2_ratio'] else None
        eq5.append(dict(sqrts=p['sqrts'], mc=p['mc'], r=p['r'], w=p['w'],
                        sdc_p1_over_r2=p['sdc_ratio']['3S1[1] + 3P_1[1]'] / (2 * p['mc'] / p['sqrts']) ** 2,
                        self_terms=max(abs(x - 1) for v in p['sigma1_9sigma2'].values() for x in v),
                        sigma3=s3, brute_force=max(abs(x - 1) for x in p['brute_force_ratio'].values())
                        if p['brute_force_ratio'] else None))
    pdd = {float(k): v for k, v in hkw['chic0_hc_pdd_over_born'].items()}
    row = qp_check_row
    ee = []
    d = json.load(open(os.path.join(folder, 'ee_dp.json')))
    q = json.load(open(os.path.join(folder, 'ee_qp.json')))
    qrec = {(r['energy'], r['point']): r for r in q['records']}
    for r in d['records']:
        e = row(r, d['modes'])
        if (r['energy'], r['point']) in qrec:
            e.update(row(qrec[(r['energy'], r['point'])], q['modes']))
        ref = pdd.get(r['energy'])
        e['reference'] = ref
        if ref is not None:
            e['predicted_vs_reference'] = abs(e['1']['predicted'] - ref) / ref
        ee.append(e)
    gg = []
    for name in sorted(n for n in os.listdir(folder) if n.startswith('gg_dp_')):
        d = json.load(open(os.path.join(folder, name)))
        gg += [row(r, d['modes']) for r in d['records']]
    gg.sort(key=lambda e: (e['energy'], e['point']))
    for e in gg:
        e['finite_directions'] = abs(e['2']['finite'] - e['1']['finite']) / abs(e['1']['finite'])
    ggq = []
    for name in sorted(n for n in os.listdir(folder) if n.startswith('gg_qp_')):
        r = json.load(open(os.path.join(folder, name)))
        x = r['result']
        ggq.append(dict(energy=r['energy'], point=r['point'], mode=r['mode'], single=x['single_norm'],
                        predicted=x['predicted_single_norm'],
                        single_dev=abs(x['single_norm'] - x['predicted_single_norm'])
                        / abs(x['predicted_single_norm']),
                        double_dev=abs(x['double_norm'] - x['predicted_double_norm']),
                        finite=x['finite_norm'], code=x['ret_code'], time=x['time']))
    ggq.sort(key=lambda e: e['energy'])
    # the mixed dual derivative against finite differences away from threshold
    # (research/pwave_fd/pw2_fd_collect.py)
    path = os.path.join(folder, 'fd2_mixed.json')
    fd2 = json.load(open(path)) if os.path.exists(path) else {}
    return dict(kernel=hkw['kernel'], eq5=eq5, eq5_fit_J1=hkw['eq5_fit_J1'], ee=ee, gg=gg, gg_qp=ggq,
                appb=summarize_appendix_b(folder), v16=summarize_two_pwave_v16(folder),
                fd2=[dict(name=k, label=FD2_LABELS[v['process']], **v) for k, v in fd2.items()])


def qp_check_row(r, modes):
    """One point of a research/two_pwave/qp_check.py record: per CTModeRun the
    poles and finite part per Born alpha_s/2pi against ONIA_IR_POLES."""
    out = dict(energy=r['energy'], point=r['point'])
    for m in modes:
        x = r['ctmode' + m]
        out[m] = dict(single=x['single_norm'], predicted=x['predicted_single_norm'],
                      single_dev=abs(x['single_norm'] - x['predicted_single_norm'])
                      / max(abs(x['predicted_single_norm']), 1e-300),
                      double=x['double_norm'], double_dev=abs(x['double_norm'] - x['predicted_double_norm']),
                      finite=x['finite_norm'], code=x['ret_code'], accuracy=x['accuracy'], time=x['time'])
    return out


def summarize_two_pwave_v16(folder):
    """TIRust da7902b with the bridge patch v16 (v16_*.json): the g g -> chic0
    chic0 points rerun against the 4f1b06c records of the tables before
    (v16_gg_chic0_chic0.json; its 'comparison' is relative to them), and the
    processes first run on it, qp_check.py records: two octets
    (v16_ggg_3p28_3p18_ct{1,2}.json, one point, one loop direction each), a
    singlet with an octet (v16_uu_chic0_3p08.json, with a CTModeRun 4 point
    and the parts of the prediction of appendix_b.py terms) and g g -> chic1
    chib0 (v16_gg_chic1_chib0.json, with its Born against the tree output).
    research/two_pwave/FIXTURES.md describes the runs."""
    path = os.path.join(folder, 'v16_gg_chic0_chic0.json')
    if not os.path.exists(path):
        return None
    rr = json.load(open(path))
    rerun = {}
    for e in rr['comparison']['dp']:
        r = rerun.setdefault(e['point'], dict(point=e['point'], c1_moved=0.0, finite_moved=0.0,
                                              c1_vs_predicted=0.0, codes_unchanged=True))
        if e['mode'] == '-1':
            r['test'] = dict(c1_moved=e['c1_vs_old'], finite_moved=e['fin_vs_old'], code=e['code'],
                             accuracy=e['acc'])
        else:
            r['c1_moved'] = max(r['c1_moved'], e['c1_vs_old'])
            r['finite_moved'] = max(r['finite_moved'], e['fin_vs_old'])
            r['c1_vs_predicted'] = max(r['c1_vs_predicted'], e['c1_vs_pred'])
        r['codes_unchanged'] = r['codes_unchanged'] and e['code'] == e['old_code']
    for e in rr['comparison']['qp']:
        r = rerun[e['point']]
        r['qp'] = dict(c1_moved=e['c1_vs_old'], finite_moved=e['fin_vs_old'], code=e['code'],
                       c1_vs_predicted=e['c1_vs_pred'])
        r['codes_unchanged'] = r['codes_unchanged'] and e['code'] == e['old_code']
    rerun = sorted(rerun.values(), key=lambda r: tuple(int(x) for x in r['point'].split('/')))

    cases = []

    def add(label, names):
        recs = {}
        for name in names:
            d = json.load(open(os.path.join(folder, name)))
            d = d.get('dp', d)
            for r in d['records']:
                e = recs.setdefault((r['energy'], r['point']), dict(process=label))
                e.update(qp_check_row(r, d['modes']))
                e['born'] = r['ctmode' + d['modes'][0]]['born']
        for key in sorted(recs):
            e = recs[key]
            e['finite_directions'] = abs(e['2']['finite'] - e['1']['finite']) / abs(e['1']['finite'])
            e['double_dev'] = max(e[m]['double_dev'] for m in ('1', '2'))
            cases.append(e)
    add('ggg', ['v16_ggg_3p28_3p18_ct1.json', 'v16_ggg_3p28_3p18_ct2.json'])
    add('so', ['v16_uu_chic0_3p08.json'])
    add('cb', ['v16_gg_chic1_chib0.json'])

    so = json.load(open(os.path.join(folder, 'v16_uu_chic0_3p08.json')))
    x = so['qp']['result']
    dp1 = next(e for e in cases if e['process'] == 'so' and (e['energy'], e['point']) ==
               (so['qp']['energy'], so['qp']['point']))
    so_qp = dict(energy=so['qp']['energy'], point=so['qp']['point'], code=x['ret_code'], time=x['time'],
                 finite=x['finite_norm'],
                 single_dev=abs(x['single_norm'] - x['predicted_single_norm']) / abs(x['predicted_single_norm']),
                 double_dev=abs(x['double_norm'] - x['predicted_double_norm']),
                 dp_finite_dev={m: abs(dp1[m]['finite'] - x['finite_norm']) / abs(x['finite_norm'])
                                for m in ('1', '2', '-1')},
                 test_accuracy=dp1['-1']['accuracy'])
    so_terms = [dict(energy=r['energy'], point=r['point'], omega=r['omega'], c1=r['c1'], predicted=r['predicted'],
                     term1=r['term1'], term2=r['term2'], term3_f1=r['term3_f1'], term3_f2=r['term3_f2'],
                     im_z=max(abs(v) for v in r['im_z']),
                     c1_vs_predicted=abs(r['c1'] - r['predicted']) / abs(r['predicted']))
                for r in so['terms']['rows']]

    cb = json.load(open(os.path.join(folder, 'v16_gg_chic1_chib0.json')))
    x = cb['born']['result']
    born = dict(tree_default=cb['tree_default'], tree=cb['born']['tree'], loop=x['born'],
                relative=abs(x['born'] - cb['born']['tree']) / cb['born']['tree'],
                energy=2 * cb['born']['point'][0][0],
                single=x['single_norm'], predicted=x['predicted_single_norm'], code=x['ret_code'])
    return dict(rerun=rerun, cases=cases, so_qp=so_qp, so_terms=so_terms, born=born)


def summarize_v16all(folder):
    """The report's examples rerun on TIRust da7902b with the bridge patch v16
    (data/raw/v16all, at the same points and settings), against the records
    of the tables before (data/raw and research/mg255_swave/data). Per group:
    the points, the stable ones (codes 1xx to 3xx) before and now, the
    largest deviation from the group's reference before and now, and how far
    the results moved at the points stable in both."""
    if not os.path.isdir(folder):
        return None
    raw = os.path.dirname(os.path.abspath(folder))
    mgdata = os.path.join(os.path.dirname(HERE), 'research', 'mg255_swave', 'data')

    def J(*p):
        return json.load(open(os.path.join(*p)))

    def ok(code):
        return code // 100 in (1, 2, 3)

    def rel(a, b):
        return abs(a - b) / abs(b) if b else abs(a)

    def below(pts):
        """Points where MadLoop's double-precision estimate is below its error
        against forced quadruple precision: count, largest error among them,
        and the one with the largest ratio."""
        b = [(rel(r['dp']['fin'], r['qp']['fin']), r) for r in pts
             if rel(r['dp']['fin'], r['qp']['fin']) > r['dp']['accuracy']]
        e, w = max(b, key=lambda x: x[0] / max(x[1]['dp']['accuracy'], 1e-300))
        return dict(count=len(b), max_error=max(x[0] for x in b),
                    worst=dict(case=w['case'], tag=w['tag'], sqrts=w['sqrts'], error=e,
                               accuracy=w['dp']['accuracy']))

    rows = []
    # Table 1 and 2 (and the TIRust column of the reducer table), against the records
    # of the old pin 1c130a81 (kept as pinned1c130a81_validate.json since the pin moved)
    new = J(folder, 'validate.json')
    old = dict((c['name'], c) for c in J(folder, 'pinned1c130a81_validate.json'))
    a = [(c['libs']['9'], old[c['name']]['libs']['9']) for c in new]
    names = [c['name'] for c in new]
    refs = current_references()

    def dev(name, r):
        # finite part against the reference (recomputed against the current
        # references, at the stable points), or the poles against the prediction
        d = r.get('max_deviation') or 0.
        if name in refs and r.get('points'):
            ref = refs[name][0]
            d = max([max(abs(p['finite_norm'] - ref[0]) / max(abs(ref[0]), 1.),
                         abs(p['single_norm'] - ref[1]), abs(p['double_norm'] - ref[2]))
                     for p in r['points'] if ok(p['ret_code'])] or [0.])
        return max(d, r.get('max_pole_deviation') or 0.)
    rows.append(dict(key='analytic', processes=len(a), points=sum(len(n['points']) for n, _ in a),
                     stable_before=sum(o['stable_points'] for _, o in a),
                     stable_now=sum(n['stable_points'] for n, _ in a),
                     dev_before=max(dev(m, o) for m, (_, o) in zip(names, a) if o['stable_points']),
                     dev_now=max(dev(m, n) for m, (n, _) in zip(names, a)),
                     moved=max(rel(x['finite'], y['finite']) for n, o in a
                               for x, y in zip(n['points'], o['points'])
                               if ok(x['ret_code']) and ok(y['ret_code']))))
    # the 2.5.5 comparison with b, t at 1e4 GeV (the setup of Tables 3 and 4 until 2026-11-27),
    # against the pinned records of that setup (pinned1e4_cmp_<case>.json)
    pts, worst = [], None
    for path in sorted(glob.glob(os.path.join(folder, 'mg255_*.json'))):
        case = os.path.basename(path)[6:-5]
        for r, o in zip(J(path), J(folder, 'pinned1e4_cmp_%s.json' % case)):
            r['case'], r['pinned'] = case, o['ml']
            pts.append(r)
    for r in pts:
        r['qp_vs_ref'] = rel(r['qp']['fin'], r['ref']['fin'])
    worst = max(pts, key=lambda r: r['qp_vs_ref'])
    rows.append(dict(key='mg255', processes=len(set(r['case'] for r in pts)), points=len(pts),
                     stable_before=sum(ok(r['pinned']['code']) for r in pts),
                     stable_now=sum(ok(r['dp']['code']) for r in pts),
                     rescued=sum(r['dp']['code'] // 100 == 3 for r in pts),
                     dev_before=max(rel(r['pinned']['fin'], r['ref']['fin']) for r in pts if ok(r['pinned']['code'])),
                     dev_now=max(rel(r['dp']['fin'], r['ref']['fin']) for r in pts if ok(r['dp']['code'])),
                     moved=max(rel(r['dp']['fin'], r['pinned']['fin']) for r in pts
                               if ok(r['dp']['code']) and ok(r['pinned']['code'])),
                     dp_vs_qp=max(rel(r['dp']['fin'], r['qp']['fin']) for r in pts),
                     qp_vs_ref=sorted(r['qp_vs_ref'] for r in pts)[-2],
                     estimate_below=below(pts),
                     soft=[dict(case=r['case'], tag=r['tag'], sqrts=r['sqrts'], code=r['dp']['code'],
                                accuracy=r['dp']['accuracy'], dp_vs_qp=rel(r['dp']['fin'], r['qp']['fin']),
                                dp_vs_ref=rel(r['dp']['fin'], r['ref']['fin']), qp_vs_ref=r['qp_vs_ref'])
                           for r in pts if not ok(r['pinned']['code'])],
                     worst_qp=dict(case=worst['case'], tag=worst['tag'], sqrts=worst['sqrts'],
                                   qp_vs_ref=worst['qp_vs_ref'], code=worst['dp']['code'])))
    # the same points with the heavy quarks excluded from the loops (mg255excl_<case>.json), the
    # setup of Tables 3 and 4 now, against their records with the old pin 1c130a81
    # (pinned1c130a81_cmp_<case>.json; research/mg255_swave/data has those of the pin of the tables)
    xp = []
    for path in sorted(glob.glob(os.path.join(folder, 'mg255excl_*.json'))):
        case = os.path.basename(path)[10:-5]
        old = J(folder, 'pinned1c130a81_cmp_%s.json' % case)
        d = J(path)
        assert [r['tag'] for r in d['rows']] == [o['tag'] for o in old]
        for r, o in zip(d['rows'], old):
            r['case'], r['ref'], r['pinned'], r['sqrts'] = case, o['ref']['3'], o['ml'], o['sqrts']
            xp.append(r)
    soft = [r for r in xp if not ok(r['pinned']['code'])]
    mt = J(folder, 'etab_ps_mt.json')
    rows.append(dict(key='mg255x', processes=len(set(r['case'] for r in xp)), points=len(xp),
                     stable_before=sum(ok(r['pinned']['code']) for r in xp),
                     stable_now=sum(ok(r['dp']['code']) for r in xp),
                     rescued=sum(r['dp']['code'] // 100 == 3 for r in xp),
                     dev_before=max(rel(r['pinned']['fin'], r['ref']['fin']) for r in xp if ok(r['pinned']['code'])),
                     dev_now=max(rel(r['dp']['fin'], r['ref']['fin']) for r in xp if ok(r['dp']['code'])),
                     moved=max(rel(r['dp']['fin'], r['pinned']['fin']) for r in xp
                               if ok(r['dp']['code']) and ok(r['pinned']['code'])),
                     dp_vs_qp=max(rel(r['dp']['fin'], r['qp']['fin']) for r in xp),
                     qp_vs_ref=max(rel(r['qp']['fin'], r['ref']['fin']) for r in xp),
                     qp_vs_ref_c1=max(abs(r['qp']['c1'] - r['ref']['c1']) for r in xp),
                     soft_dp_vs_qp=max(rel(r['dp']['fin'], r['qp']['fin']) for r in soft),
                     estimate_below=below(xp),
                     etab_point=dict(qp_vs_ref=rel(next(r['qp']['fin'] for r in xp if r['case'] == 'gg_etabg'
                                                        and r['tag'] == 'PS.input'), mt['reference']),
                                     mt1e4_vs_ref=rel(mt['runs']['mt1e4 mode4']['finite_norm'], mt['reference']),
                                     mt1e5_vs_ref=rel(mt['runs']['mt1e5 mode4']['finite_norm'], mt['reference']),
                                     directions=rel(mt['runs']['mt1e4 mode5']['finite_norm'],
                                                    mt['runs']['mt1e4 mode4']['finite_norm']))))
    # Table 5: J/psi polarisations
    pol, ref = J(folder, 'pol.json'), J(mgdata, 'pol_gg_jpsig.json')
    pin = [(p, o['ml']['%s_pin_-1' % p]) for o in ref for p in ('all', 'T', 'L')]
    rows.append(dict(key='pol', processes=1, points=3 * len(ref),
                     stable_before=sum(ok(x['code']) for _, x in pin),
                     stable_now=sum(ok(x['ret_code']) for p in ('all', 'T', 'L') for x in pol['%s_-1' % p]),
                     rescued=sum(x['ret_code'] // 100 == 3 for p in ('all', 'T', 'L') for x in pol['%s_-1' % p]),
                     dev_before=max(rel(x['fin'], o['ref'][p]['fin']) for o in ref for p in ('all', 'T', 'L')
                                    for x in [o['ml']['%s_pin_-1' % p]] if ok(x['code'])),
                     dev_now=max(rel(x['finite_norm'], o['ref'][p]['fin']) for p in ('all', 'T', 'L')
                                 for x, o in zip(pol['%s_-1' % p], ref)),
                     qp_vs_ref=max(rel(x['finite_norm'], o['ref'][p]['fin']) for p in ('all', 'T', 'L')
                                   for x, o in zip(pol['%s_4' % p], ref))))
    # Tables 6 and 7: P waves (poles against the prediction)
    pw = []
    for path in sorted(glob.glob(os.path.join(folder, 'pw_check_*.json'))):
        case = os.path.basename(path)[9:-5]
        pw += list(zip(J(path)[case], J(raw, 'pwave', 'pw_check_%s.json' % case)[case]))
    rows.append(dict(key='pwave', processes=len(glob.glob(os.path.join(folder, 'pw_check_*.json'))),
                     points=len(pw), stable_before=sum(ok(y['ret_code']) for _, y in pw),
                     stable_now=sum(ok(x['ret_code']) for x, _ in pw),
                     dev_before=max(abs(y['single_norm'] - y['predicted_single_norm']) for _, y in pw),
                     dev_now=max(abs(x['single_norm'] - x['predicted_single_norm']) for x, _ in pw),
                     moved=max(rel(x['finite'], y['finite']) for x, y in pw if y['finite'])))
    # Tables 8 and 9: J/psi chi_cJ (angular averages against Wang, Ma and Chao)
    sp = []
    for tag in ('', 'exact_'):
        for j in (0, 1, 2):
            x = list(J(folder, 'psi_chic_%s%d.json' % (tag, j))['cases'].values())[0]['modes']
            y = list(J(raw, 'pwave', 'psi_chic_%s%d.json' % (tag, j))['cases'].values())[0]['modes']
            sp += [(x[m], y[m], m) for m in x]
    rows.append(dict(key='sp', processes=3, points=sum(len(x['points']) for x, _, _ in sp),
                     stable_before=sum(ok(p['ret_code']) for _, y, _ in sp for p in y['points']),
                     stable_now=sum(ok(p['ret_code']) for x, _, _ in sp for p in x['points']),
                     dev_before=max(y['c0_relative_deviation'] for _, y, m in sp if m == '-1'),
                     dev_now=max(x['c0_relative_deviation'] for x, _, m in sp if m == '-1'),
                     qp_before=max(y['c0_relative_deviation'] for _, y, m in sp if m != '-1'),
                     qp_now=max(x['c0_relative_deviation'] for x, _, m in sp if m != '-1'),
                     moved=max(rel(x['c0'], y['c0']) for x, y, _ in sp)))
    # Table 10: the QP floor
    fl = []
    for case in ('chic2', 'etac'):
        fl += list(zip(J(folder, 'qp_floor_%s.json' % case)['rows'], J(raw, 'pwave', 'qp_floor_%s.json' % case)['rows']))
    rows.append(dict(key='qpfloor', processes=2, points=sum(len(x['points']) for x, _ in fl),
                     dev_before=max(y['dev_qp_sum'] for _, y in fl), dev_now=max(x['dev_qp_sum'] for x, _ in fl),
                     moved=max(rel(x['c0_madloop'], y['c0_madloop']) for x, y in fl)))
    # Tables 12 and 15: e+ e- -> chic0 hc
    ee = []
    for tag in ('dp', 'qp'):
        for x, y in zip(J(folder, 'ee_%s.json' % tag)['records'], J(raw, 'two_pwave', 'ee_%s.json' % tag)['records']):
            ee += [(x[k], y[k]) for k in x if k.startswith('ctmode')]
    t2 = []
    for tag in ('dp', 'qp'):
        t2 += list(zip(J(folder, 'appb_table2_%s.json' % tag)['rows'], J(raw, 'two_pwave', 'appb_table2_%s.json' % tag)['rows']))
    rows.append(dict(key='ee2p', processes=1, points=len(ee) + len(t2),
                     stable_before=sum(ok(y['ret_code']) for _, y in ee) + sum(ok(y['code']) for _, y in t2),
                     stable_now=sum(ok(x['ret_code']) for x, _ in ee) + sum(ok(x['code']) for x, _ in t2),
                     dev_before=max([abs(y['single_norm'] - y['predicted_single_norm']) for _, y in ee
                                     if ok(y['ret_code'])] +
                                    [abs(y['c1'] - y['predicted']) for _, y in t2 if ok(y['code'])]),
                     dev_now=max([abs(x['single_norm'] - x['predicted_single_norm']) for x, _ in ee
                                  if ok(x['ret_code'])] +
                                 [abs(x['c1'] - x['predicted']) for x, _ in t2 if ok(x['code'])]),
                     moved=max([rel(x['finite'], y['finite']) for x, y in ee] +
                               [abs(x['c1'] - y['c1']) for x, y in t2])))
    # Table 14: unequal constituent masses
    bc = []
    for tag in ('bc1p1', 'bc3p1', 'bc1p8'):
        bc += list(zip(J(folder, 'appb_unequal_%s.json' % tag)['rows'],
                       J(raw, 'two_pwave', 'appb_unequal_fixed_%s.json' % tag)['rows']))
    rows.append(dict(key='bc', processes=3, points=len(bc), stable_before=sum(ok(y['code']) for _, y in bc),
                     stable_now=sum(ok(x['code']) for x, _ in bc),
                     dev_before=max(y['dev_predicted'] for _, y in bc), dev_now=max(x['dev_predicted'] for x, _ in bc),
                     moved=max(abs(x['c1'] - y['c1']) for x, y in bc)))
    return dict(rows=rows)


# Table 2 (tab:chic0hc) of the two-P-wave manuscript,
# Manuscript/Quarkonium_FKS/JHEP_2Pwave/paper.tex: (m_c, sqrt(s)) -> the
# 1/eps of e+ e- -> chic0 hc per Born alpha_s/2pi, eq. (B.2), seven digits.
PAPER_TABLE2 = {(1.5, 6.5): 0.7193285, (1.5, 10.58): 0.7099925, (1.5, 30.0): 0.6746970,
                (1.5, 100.0): 0.6674548, (1.5, 1000.0): 0.6666747, (1.55, 10.6): 0.71157570}


def summarize_appendix_b(folder):
    """research/two_pwave/appendix_b.py: e+ e- -> chic0 hc at the points of
    the manuscript's table 2 (appb_table2_*.json; per point the
    double-precision result, or quadruple precision where it was run), and
    the 1/eps of g g -> chic0 chic0 split into the terms of its eq. (B.2)
    (appb_terms_gg.json)."""
    rows = {}
    for name in sorted(n for n in os.listdir(folder) if n.startswith('appb_table2_')):
        for r in json.load(open(os.path.join(folder, name)))['rows']:
            rows.setdefault((r['m_c'], r['energy'], r['point']), {})[r['mode']] = r
    table2 = []
    for (mc, energy, point), by_mode in sorted(rows.items()):
        paper = PAPER_TABLE2[(mc, energy)]
        e = dict(m_c=mc, energy=energy, point=point, omega=next(iter(by_mode.values()))['omega'], paper=paper)
        for mode, r in by_mode.items():
            e[mode] = dict(c1=r['c1'], predicted=r['predicted'], c2=r['c2'], code=r['code'],
                           c1_vs_predicted=abs(r['c1'] - r['predicted']) / abs(r['predicted']),
                           c1_vs_paper=abs(r['c1'] - paper), predicted_vs_paper=abs(r['predicted'] - paper))
        table2.append(e)
    path = os.path.join(folder, 'appb_terms_gg.json')
    terms = []
    if os.path.exists(path):
        for r in json.load(open(path))['rows']:
            terms.append(dict(r, c1_vs_predicted=abs(r['c1'] - r['predicted']) / abs(r['predicted']),
                              sum_vs_predicted=abs(r['term1'] + sum(r['term2']) + r['term3'] - r['predicted'])
                              / abs(r['predicted'])))
    unequal = []
    for state, label in UNEQUAL_STATES:
        path = os.path.join(folder, 'appb_unequal_%s.json' % state)
        if not os.path.exists(path):
            continue
        rows = json.load(open(path))['rows']
        unequal.append(dict(
            state=state, label=label, npoints=len({(r['energy'], r['point']) for r in rows}),
            modes=sorted({r['mode'] for r in rows}), energies=sorted({r['energy'] for r in rows}),
            daughters=sorted({d['label'] for r in rows for d in r['daughters']}),
            max_dev_no_self=max(r['dev_no_self'] for r in rows),
            dev_predicted=[min(r['dev_predicted'] for r in rows), max(r['dev_predicted'] for r in rows)],
            self_ldme8=[min(r['self_ldme8'] for r in rows), max(r['self_ldme8'] for r in rows)],
            self_ldme_kappa=max(abs(r['self_ldme_kappa']) for r in rows),
            self_ldme_kappa_by_daughter={lab: max(abs(d['self'] + d['ldme_kappa']) for r in rows
                                                  for d in r['daughters'] if d['label'] == lab)
                                         for lab in sorted({d['label'] for r in rows for d in r['daughters']},
                                                           reverse=True)},
            codes=sorted({r['code'] for r in rows})))
        path = os.path.join(folder, 'appb_unequal_fixed_%s.json' % state)
        if os.path.exists(path):
            rows = json.load(open(path))['rows']
            unequal[-1]['fixed'] = dict(max_dev=max(r['dev_predicted'] for r in rows),
                                        codes=sorted({r['code'] for r in rows}), npoints=len(rows))
    return dict(table2=table2, terms_gg=terms, unequal=unequal)


# research/pwave_fd/unequal_mass.py outputs (appb_unequal_<state>.json):
# e+ e- > STATE b c~ / z t t~ QED=2 [virt=QCD], loop_sm_onia-c_mass
UNEQUAL_STATES = [('bc1p1', r'B_c [""^1 P_1^((1))]'), ('bc3p1', r'B_c [""^3 P_1^((1))]'),
                  ('bc1p8', r'B_c [""^1 P_1^((8))]')]


def summarize_qp_floor(folder):
    """research/pwave_fd/qp_floor.py (qp_floor_<case>.json): per (m_b, m_t),
    the cancellation between counterterms and loop groups, and the angular
    average of the finite part from MadLoop (groups rounded to double
    precision) and from the quadruple-precision sum."""
    out = {}
    for case in ('chic2', 'etac'):
        path = os.path.join(folder, 'qp_floor_%s.json' % case)
        if not os.path.exists(path):
            continue
        r = json.load(open(path))
        out[case] = [dict({k: row[k] for k in ('m_b', 'm_t', 'c0_madloop', 'c0_qp_sum', 'max_cancellation',
                                              'max_rounding')},
                          rounding_average=abs(row['c0_madloop'] - row['c0_qp_sum']) / abs(row['c0_qp_sum']),
                          dev_madloop=row.get('dev_madloop'), dev_qp_sum=row.get('dev_qp_sum'))
                     for row in r['rows']]
    return out


def summarize_psi_chic(folder, pattern='psi_chic_%d.json'):
    """e+ e- -> J/psi chi_cJ (research/pwave_fd/psi_chic.py, psi_chic_<J>.json;
    psi_chic_exact_<J>.json: --exact, momenta exact in binary64):
    the cross-section average of the finite part against Wang, Ma and Chao,
    the poles, the LO helicity shares and the helicity groups against Dong,
    Feng and Jia, per CTModeRun mode."""
    rows = []
    for J in (0, 1, 2):
        path = os.path.join(folder, pattern % J)
        if not os.path.exists(path):
            continue
        r = json.load(open(path))
        case = r['cases'][str(J)]
        modes = {}
        for mode, a in case['modes'].items():
            modes[mode] = {k: a[k] for k in (
                'c0', 'c0_reference', 'c0_relative_deviation', 'form_residual_born',
                'form_residual_virtual', 'lo_shares', 'lo_shares_reference', 'lo_share_deviation',
                'group_A_nf4', 'group_A_dfj_table2', 'max_pole', 'max_pole_deviation',
                'max_predicted_pole', 'codes', 'max_accuracy', 'ms_per_point')}
            modes[mode]['npoints'] = len(a['points'])
            modes[mode]['stable'] = sum(1 for p in a['points'] if p['ret_code'] // 100 in (1, 2, 3))
        rows.append(dict(J=J, label=r'e^+ e^- -> J\/psi thin chi_(c %d)' % J, process=case['process'],
                         energy=r['energy'], mu=r['mu'], mc=r['mc'], tirust=r['tirust'],
                         nodes=len(r['nodes']), exact=r.get('exact', False), modes=modes,
                         qp_directions_max_difference=case.get('qp_directions_max_difference')))
    return rows


# Typst math labels of the loop-induced and decay cases
LI_LABELS = {
    'ups_etac_a': r'Upsilon -> eta_c thin gamma',
    'gg_jpsi_ups': r'g g -> J\/psi thin Upsilon',
    'chib0_jpsi_a': r'chi_(b 0) -> J\/psi thin gamma',
    'chib1_jpsi_a': r'chi_(b 1) -> J\/psi thin gamma',
    'chib2_jpsi_a': r'chi_(b 2) -> J\/psi thin gamma',
    'ups_chic0_a': r'Upsilon -> chi_(c 0) thin gamma',
    'ups_chic2_a': r'Upsilon -> chi_(c 2) thin gamma',
    'chib0_hc_a': r'chi_(b 0) -> h_c thin gamma',
    'chib2_hc_a': r'chi_(b 2) -> h_c thin gamma',
    'chib0_etac8_g': r'chi_(b 0) -> c overline(c) thin [""^1 P_1^((8))] thin g',
    'hb_jpsi8_g': r'h_b -> c overline(c) thin [""^3 P_0^((8))] thin g',
    'ups8_etac8_g': r'b overline(b) thin [""^3 P_0^((8))] -> c overline(c) thin [""^1 P_1^((8))] thin g',
    'gg_hc_hb': r'g g -> h_c thin h_b',
}
DECAY_LABELS = {
    '1s08_gg': r'c overline(c) thin [""^1 S_0^((8))] -> g g',
    '3s18_uu': r'c overline(c) thin [""^3 S_1^((8))] -> u overline(u)',
    '3p08_gg': r'c overline(c) thin [""^3 P_0^((8))] -> g g',
    '3p28_gg': r'c overline(c) thin [""^3 P_2^((8))] -> g g',
    '1s08_uug': r'c overline(c) thin [""^1 S_0^((8))] -> u overline(u) g',
    '3s18_ggg': r'c overline(c) thin [""^3 S_1^((8))] -> g g g',
    '3p18_uug': r'c overline(c) thin [""^3 P_1^((8))] -> u overline(u) g',
    'ups3p08_3p08c_aa': r'b overline(b) thin [""^3 P_0^((8))] -> c overline(c) thin [""^3 P_0^((8))] thin gamma gamma',
    'ups3p08_chic0_ag': r'b overline(b) thin [""^3 P_0^((8))] -> chi_(c 0) thin gamma g',
    'chib0_chic0_gg': r'chi_(b 0) -> chi_(c 0) thin g g',
    'etac': 'eta_c', 'chic0': 'chi_(c 0)', 'chic1': 'chi_(c 1)', 'chic2': 'chi_(c 2)',
}


def _rel(a, b):
    return abs(a / b - 1.) if b else abs(a)


def _parse_fd(path):
    """The blocks of research/loop_induced/pw_fd.py's output: per case and
    differentiated pair K, the step h and the colour-weighted deviation of
    the finite-difference amplitudes from the dual ones (and of their 1/eps
    part, for two P waves)."""
    import re
    blocks = []
    for line in open(path):
        m = re.match(r'#### (\w+) \(K=(\d)(?:, companion (.*))?\)', line)
        if m:
            blocks.append(dict(name=m.group(1), label=LI_LABELS[m.group(1)], K=int(m.group(2)),
                               companion=m.group(3), h=[], finite=[], single=[]))
            continue
        m = re.match(r'h = (\S+) GeV: colour-weighted amplitudes \|W_FD - W_dual\|/\|W_dual\| (\S+);',
                     line)
        if m and blocks:
            blocks[-1]['h'].append(float(m.group(1)))
            blocks[-1]['finite'].append(float(m.group(2)))
            continue
        m = re.match(r'\s+1/eps: colour-weighted amplitudes (\S+);', line)
        if m and blocks:
            blocks[-1]['single'].append(float(m.group(1)))
    return blocks


def summarize_loop_induced(folder):
    """Loop-induced processes (research/loop_induced/data): li_check.py's
    frames, loop directions, quadruple precision, poles and helicity sums;
    g g > Jpsi Upsilon against HELAC-Onia; the P waves against finite
    differences (pw_fd.py); the predicted poles of two P waves."""
    import re
    li = json.load(open(os.path.join(folder, 'li_results.json')))
    cases = []
    for name in ('ups_etac_a', 'chib0_jpsi_a', 'chib0_hc_a', 'gg_jpsi_ups'):
        c = li[name]
        d = c['default']
        n = len(d) // 2
        rest, moved = d[:n], d[n:]
        row = dict(name=name, label=LI_LABELS[name], process=c['process'], finite=rest[0]['finite'],
                   frames=max(_rel(m['finite'], r['finite']) for r, m in zip(rest, moved)),
                   directions=max(_rel(c['mode%d' % m][k]['finite'], rest[k]['finite'])
                                  for m in (1, 2) for k in range(n)),
                   qp=max(_rel(c['mode4'][k]['finite'], rest[k]['finite']) for k in range(n)),
                   codes=sorted({r['ret_code'] for r in d}),
                   helicities=_rel(sum(c['hel']['configs']) / c['hel']['helavg'], c['hel']['sum']))
        every = d + [r for m in (1, 2, 4) for r in c['mode%d' % m]]
        if 'predicted_single' in d[0]:
            row.update(single=rest[0]['single'] / rest[0]['finite'],
                       double=rest[0]['double'] / rest[0]['finite'],
                       pole_prediction=max(max(_rel(r['single'], r['predicted_single']),
                                               _rel(r['double'], r['predicted_double']))
                                           for r in every))
        else:
            row.update(poles=max((abs(r['single']) + abs(r['double'])) / abs(r['finite'])
                                 for r in every))
        cases.append(row)
    helac = []
    for name, p in json.load(open(os.path.join(folder, 'helac_psiY.json')))['points'].items():
        helac.append(dict(name=name, sqrt_s=p['sqrt_s'], code=p['ret_code'], accuracy=p['accuracy'],
                          deviation=p['madloop'] / p['helac_mg0'] - 1.,
                          qp=(p['madloop_qp'] / p['helac_mg0'] - 1.) if 'madloop_qp' in p else None,
                          gluon_mass=p['helac_mg1e10'] / p['helac_mg0'] - 1.))
    helac.sort(key=lambda r: (r['sqrt_s'], r['name']))
    poles = {}
    pat = re.compile(r'mode\s+(-?\d+)\s+(rest|moved)?\s*\|M\|\^2 (\S+) 1/eps (\S+) pred (\S+) '
                     r'\((\S+)\)\s*\|?\s*1/eps\^2 (\S+) pred (\S+) \((\S+)\) code (\d+)')
    name = None
    for line in open(os.path.join(folder, 'pw2_poles_predicted.txt')):
        m = re.match(r'== (\w+)', line)
        if m:
            name = m.group(1)
            continue
        m = pat.search(line)
        if not m or name is None:
            continue
        mode, frame = int(m.group(1)), m.group(2) or 'rest'
        msq, single, double = float(m.group(3)), float(m.group(4)), float(m.group(7))
        row = poles.setdefault(name, dict(name=name, label=LI_LABELS[name], finite=msq,
                                          single=single / msq, double=double / msq, codes=[]))
        key = 'qp' if mode == 4 else 'dp_%s' % frame
        dev = row.setdefault(key, [0., 0.])
        row[key] = [max(dev[0], abs(float(m.group(6)))), max(dev[1], abs(float(m.group(9))))]
        if int(m.group(10)) not in row['codes']:
            row['codes'].append(int(m.group(10)))
    return dict(cases=cases, helac=helac, poles=list(poles.values()),
                fd1=_parse_fd(os.path.join(folder, 'pw_fd_results.txt')),
                fd2=_parse_fd(os.path.join(folder, 'pw2_fd_results.txt')))


def summarize_decays(folder):
    """One-loop decays of bound states (research/onium_decay/data): the
    He-Huang widths of H -> l+ l- gamma (hh.py, the m12 cut), the
    colour-octet decays against the time-reversed productions (octet.py),
    and the P-wave decays into a P-wave state (ppwave.py)."""
    alpha = json.load(open(os.path.join(folder, 'hh_alpha_fit.json')))
    hh = [dict(state=e['state'], label=DECAY_LABELS[e['state']], lepton=e['lepton'],
               cut=float(e['cut']), LO=e['LO'], LO_HH=e['LO_HH'], NLO=e['LO'] + alpha[e['state']]['alpha_s'] * e['C'],
               NLO_HH=e['NLO_HH'], NLO_nf4=e['NLO_nf4'], K=e['K'], max_pole=e['max_pole'],
               points=sum(e['codes'].values()), stable=e['codes'].get('213', 0))
          for e in json.load(open(os.path.join(folder, 'hh_summary_mhcut.json')))]
    fits = [dict(state=s, label=DECAY_LABELS[s], alpha_s=a['alpha_s'], nf4=a['nf4'],
                 max_res=a['max_res']) for s, a in alpha.items()]
    oc = json.load(open(os.path.join(folder, 'octet_results.json')))
    two_body, three_body = [], []
    for name, r in oc.items():
        if name.startswith('_'):
            continue
        if 'production' in r:
            dec, prod = r['decay'], r['production']
            every = dec + prod
            two_body.append(dict(
                name=name, label=DECAY_LABELS[name], finite=dec[0]['finite_norm'],
                vs_production=max(_rel(a['finite_norm'], b['finite_norm']) for a, b in zip(dec, prod)),
                frames=_rel(dec[1]['finite_norm'], dec[0]['finite_norm']),
                poles=max(max(_rel(a['single_norm'], a['predicted_single_norm']),
                              _rel(a['double_norm'], a['predicted_double_norm'])) for a in every),
                born_vs_tree=_rel(dec[0]['born'], r['tree_born']),
                single=dec[0]['single_norm'], double=dec[0]['double_norm']))
        else:
            pts = r['points']
            three_body.append(dict(
                name=name, label=DECAY_LABELS[name], finite=pts[0]['finite_norm'],
                single=pts[0]['single_norm'], double=pts[0]['double_norm'],
                poles=max(max(_rel(a['single_norm'], a['predicted_single_norm']),
                              _rel(a['double_norm'], a['predicted_double_norm'])) for a in pts),
                accuracy=max(a['accuracy'] for a in pts)))
    pp = json.load(open(os.path.join(folder, 'ppwave_results.json')))
    pp_rows = []
    for name in ('ups3p08_3p08c_aa', 'ups3p08_chic0_ag', 'chib0_chic0_gg'):
        r = pp[name]
        d = r['default']
        n = len(d) // 2
        rest, moved = d[:n], d[n:]
        diff = lambda a: abs(a['single_norm'] - a['predicted_single_norm'])
        row = dict(name=name, label=DECAY_LABELS[name], process=r['process'],
                   born_vs_tree=max(_rel(a['born'], t) for a, t in zip(rest, r['tree_born'])),
                   single=[a['single_norm'] for a in rest], double=[a['double_norm'] for a in rest],
                   dp_rest=[diff(a) for a in rest], dp_moved=[diff(a) for a in moved],
                   terms=[[t['T1'], t['T2'][0], t['T2'][1], t['T3']] for t in r['terms']],
                   finite=[a['finite_norm'] for a in rest],
                   frames=max(_rel(m['finite_norm'], a['finite_norm']) for a, m in zip(rest, moved)),
                   directions=max(_rel(r['mode1'][k]['finite_norm'], r['mode2'][k]['finite_norm'])
                                  for k in range(n)),
                   accuracy=max(a['accuracy'] for a in d))
        if 'mode4' in r:
            row.update(qp=[diff(a) for a in r['mode4']],
                       qp_finite=max(_rel(a['finite_norm'], q['finite_norm'])
                                     for a, q in zip(rest, r['mode4'])))
        pp_rows.append(row)
    return dict(hh=hh, fits=fits, two_body=two_body, three_body=three_body, ppwave=pp_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation')
    parser.add_argument('--validation-extra', nargs='*', default=[])
    parser.add_argument('--timing')
    parser.add_argument('--reducers')
    parser.add_argument('--mg255', help='research/mg255_swave/data')
    parser.add_argument('--pwave', help='data/raw/pwave')
    parser.add_argument('--two-pwave', help='data/raw/two_pwave')
    parser.add_argument('--v16all', help='data/raw/v16all (the examples on TIRust da7902b + v16)')
    parser.add_argument('--loop-induced', help='research/loop_induced/data')
    parser.add_argument('--decays', help='research/onium_decay/data')
    parser.add_argument('--git', default='')
    parser.add_argument('--date', default='')
    args = parser.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if args.validation:
        with open(os.path.join(DATA, 'validation.json'), 'w') as f:
            extra = [e for path in args.validation_extra
                     for e in summarize_validation(json.load(open(path)))]
            json.dump(merge_extra(summarize_validation(json.load(open(args.validation))), extra),
                      f, indent=1)
    if args.reducers:
        with open(os.path.join(DATA, 'reducers.json'), 'w') as f:
            json.dump(summarize_reducers(json.load(open(args.reducers))), f, indent=1)
    if args.timing:
        rows = []
        order = ['uux_z', 'gg_ttx', 'uux_zgg', 'gg_h', 'gg_etac8', 'gg_psig']
        paths = sorted(glob.glob(os.path.join(args.timing, '*.json')),
                       key=lambda q: (order.index(os.path.basename(q)[:-5])
                                      if os.path.basename(q)[:-5] in order else 99, q))
        for path in paths:
            r = json.load(open(path))
            if 'pairs' not in r:
                continue
            rows.append(dict(name=os.path.splitext(os.path.basename(path))[0],
                             onia='(' in r['process'],
                             process=r['process'], model=r['model'], libs=r['libs'],
                             npoints=r['npoints'], pairs=len(r['pairs']),
                             base_ms=r['base_ms'], cand_ms=r['cand_ms'],
                             median_ratio=r['median_ratio'], geomean_ratio=r['geomean_ratio'],
                             upper95=r['upper95'], identical=r['identical'],
                             max_relative_difference=r['max_relative_difference']))
        with open(os.path.join(DATA, 'timing.json'), 'w') as f:
            json.dump(rows, f, indent=1)
    if args.mg255:
        with open(os.path.join(DATA, 'mg255.json'), 'w') as f:
            json.dump(summarize_mg255(args.mg255), f, indent=1)
        pol = summarize_mg255_pol(args.mg255)
        if pol is not None:
            with open(os.path.join(DATA, 'mg255_pol.json'), 'w') as f:
                json.dump(pol, f, indent=1)
    if args.pwave:
        with open(os.path.join(DATA, 'pwave.json'), 'w') as f:
            json.dump(summarize_pwave(args.pwave), f, indent=1)
    if args.two_pwave:
        with open(os.path.join(DATA, 'two_pwave.json'), 'w') as f:
            json.dump(summarize_two_pwave(args.two_pwave), f, indent=1)
    if args.v16all:
        with open(os.path.join(DATA, 'v16all.json'), 'w') as f:
            json.dump(summarize_v16all(args.v16all), f, indent=1)
    if args.loop_induced:
        with open(os.path.join(DATA, 'loop_induced.json'), 'w') as f:
            json.dump(summarize_loop_induced(args.loop_induced), f, indent=1)
    if args.decays:
        with open(os.path.join(DATA, 'decays.json'), 'w') as f:
            json.dump(summarize_decays(args.decays), f, indent=1)
    meta = dict(
        revision=args.git, date=args.date, host='AMD EPYC 9754 (shared host)',
        baseline=BASELINE, commits=commits(BASELINE), decisions=DECISIONS,
        libnames={'9': 'TIRust (9)', '3': 'IREGI (3)', '8': 'NinjaRS (8)', '6': 'Ninja (6)',
                  '7': 'COLLIER (7)', '1': 'CutTools (1)'},
        status_lines=STATUS_LINES, open_items=OPEN_ITEMS, perf_note=PERF_NOTE)
    with open(os.path.join(DATA, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)


if __name__ == '__main__':
    main()
