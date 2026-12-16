#!/usr/bin/env python3
"""Replay scalar stage 2 in a private copy and trace the selected luminosity row.

Only completed, nominal KL studies with fixed-flow sampling, full Δr strength,
one trial and no ceiling. When the H rows are regrouped, log each move
and replay the component sums in the actual order of the additions.
Replay requires the original build
dependencies. Never modify the source export or the production templates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from analyse_histories import records

CATEGORIES = ('moved', 'virtual', 'unsupported', 'no_opposite', 'above_start',
              'capacity', 'unmarked', 'damping', 'retry')
FIELDS = ('mode', 'stream', 'kind', 'sector', 'sister', 'raw', 'keep', 'start',
          'kt', 'emitted_pt', 'trial_pt', *CATEGORIES,
          *(f'w{i}' for i in range(1, 16)), 'isr_real', 'isr_g', 'isr_mc',
          'offdiag', 'min_fold', 'max_fold', 'neg_folds', 'remnant',
          'changed_remnant', 'flat', 'flat_size', 'censored')
CUT_FIELDS = ('born_only', 'real_only', 'both_pass', 'abs_born_only', 'abs_real_only',
              'abs_both_pass', 'real_when_cut', 'mc_when_cut', 'jet_loss', 'abs_jet_loss')


def insert_once(text, anchor, line, *, before=False):
    if text.count(anchor) != 1:
        raise ValueError(f'incompatible version of generator near {anchor!r}')
    patch = line + '\n' + anchor if before else anchor + '\n' + line
    return text.replace(anchor, patch)


def instrument(private, proposals=False, totals_only=False, *, grouped=False):
    """Observe the copied scalar path without consuming random numbers."""
    path = private / 'deltar_mint.f'
    source = text = path.read_text()
    current = 'mg7_deltar_first_v2' in text
    text = insert_once(text, '      subroutine deltar_apply(born,xbjrk,valid)',
                       '      use sign_trace, only: remember_point,remember_start,remember_trial,remember_checked')
    text = insert_once(text, '      deltar_scale_owner=0',
                       '      call remember_point(' + ('deltar_profile' if current else '') + ')')
    if current:
        text = insert_once(text, '            call guard_trial(pt,forced_pt_max,row_cap)',
                           '            call remember_checked(js,pt)')
    text = insert_once(text, '      start=emsca_S_hard(src,fold)', '      call remember_start(is,start)')
    text = insert_once(text, '         if (rc.eq.2) then',
                       '         call remember_trial(js,rc,pt,ids,col,p,seeds(1))', before=True)
    observer = Path(__file__).with_name('sign_trace.f').read_text()
    if grouped and not totals_only:
        # Keep weight_lines independent of the module that consumes it.
        weights = private/'weight_lines.f'
        if weights.resolve().parent != private.resolve():
            raise ValueError('expected local weight_lines.f')
        weights.write_text(insert_once(weights.read_text(),
                           '                  unwgt(jj,ii)=unwgt(jj,ii)+unwgt(j,i)',
                           '                  call trace_history_move(i,j,ii,jj)', before=True))
        observer += """
      subroutine trace_history_move(src,srow,dst,drow)
      use sign_trace,only: remember_move
      implicit none
      integer src,srow,dst,drow
      call remember_move(src,srow,dst,drow)
      end
"""
    if proposals:
        # The bridge is external because weight_lines and the observer
        # themselves use mint_module. Never add a cyclic module dependency.
        main = private/'mint_module.f90'
        if main.resolve().parent != private.resolve():
            raise ValueError('expected a local MINT module')
        main.write_text(insert_once(main.read_text(), '       call check_upper_bound(vn,found_point)',
                                    '       call trace_proposal(vn,found_point,bound,f(1),f(2))'))
        observer = insert_once(observer, '      public reset_trace,remember_native,remember_collinear,remember_pdf,remember_cuts',
                               '      public proposal')
        observer = insert_once(observer, '      subroutine record_sign(vn)',
                               Path(__file__).with_name('sign_proposals.f').read_text(), before=True)
        observer += f"""
      subroutine trace_proposal(vn,hit,bound,j,i)
      use sign_trace,only: proposal
      implicit none
      integer vn
      logical hit
      double precision bound,j,i
      call proposal(vn,hit,bound,j,i,{'.false.' if totals_only else '.true.'})
      end
"""
    path.write_text(observer + '\n' + (source if totals_only else text))
    if totals_only:
        return
    path = private / 'driver_mintMC.f'
    text = insert_once(path.read_text(), '      use deltar_mint, only: deltar_check,deltar_report',
                       '      use sign_trace, only: record_sign')
    text = insert_once(text, '               call select_native_event(event_weight,x,weight)',
                       '               call record_sign(vn)')
    text = insert_once(text, '      use deltar_mint, only: deltar_apply',
                       '      use sign_trace, only: reset_trace,remember_cuts,jet_failed,real_failed_jet')
    text = insert_once(text, '            if(.not.MCExplicitKLSum.or.calibrating_spread.or.',
                       '            call remember_cuts(first_native_H,icontr,passcuts_nbody,passcuts_n1body)',
                       before=True)
    text = insert_once(text, '            call reset_folded_virtual',
                       '            call reset_trace(fks_configs,product(ifold(:ndim)))')
    text = insert_once(text, '\n      use mc_native_points, only: native_history_cursor,native_flow_cursor',
                       '      use sign_trace, only: remember_native,remember_cuts,jet_failed,real_failed_jet')
    for assignment in ('passcuts_n1body=passcuts(p,rwgt)', 'h%cuts_real=passcuts(h%pn,rwgt)'):
        text = insert_once(text, '            '+assignment, '            jet_failed=.false.', before=True)
        text = insert_once(text, '            '+assignment, '            real_failed_jet=jet_failed')
    text = insert_once(text, '            do ict=h%first_alt,icontr',
                       '            call remember_cuts(h%first_alt,icontr,h%cuts_born,h%cuts_real)\n'
                       '            call remember_native(h%owner,ifold_counter,h%first_alt,icontr,probne_native)',
                       before=True)
    path.write_text(text)
    path = private / 'cuts.f'
    text = insert_once(path.read_text(), '      logical function passcuts_user(p,istatus,ipdg)',
                       '      use sign_trace, only: jet_failed')
    text = insert_once(text, '      passcuts_user = passcuts_user .and.passcuts_jets(p_reco,pQCD,nQCD)',
                       '      jet_failed=.not.passcuts_user')
    path.write_text(text)
    path = private / 'fks_singular.f'
    text = insert_once(path.read_text(), '      subroutine compute_collinear_counter_term(replace_MC_subt)',
                       '      use sign_trace, only: remember_collinear\n      use weight_lines, only: icontr')
    text = insert_once(text, '      double precision one,s_c,fks_Sij,fx_c,deg_xi_c,deg_lxi_c,wgt1,wgt3,g22,replace_MC_subt',
                       '      double precision trace_local\n      integer trace_before')
    text = insert_once(text, '          wgt1=wgt1-amp_split(iamp)*s_c*f_c/g22',
                       '          trace_local=wgt1')
    add = '        if (wgt1.ne.0d0 .or. wgt3.ne.0d0) call add_wgt(5,orders,wgt1,0d0,wgt3)'
    text = insert_once(text, add, '        if (y_ij_fks_ev.le.1d0-deltaS) trace_local=wgt1\n'
                       '        trace_before=icontr', before=True)
    text = insert_once(text, add, '        if (icontr>trace_before) call remember_collinear(icontr,trace_local)')
    text = insert_once(text, '      subroutine include_PDF_and_alphas',
                       '      use sign_trace, only: remember_pdf')
    text = insert_once(text, '         wgts(iwgt,i)=xlum * wgt_wo_pdf',
                       '         if (itype(i)==5) call remember_pdf(i,iproc,parton_iproc(:,i),wgt_wo_pdf)')
    path.write_text(text)


def replay(export, out, jobs, proposals=False, totals_only=False, build_only=False):
    proposals = proposals or totals_only
    if build_only and not totals_only:
        raise ValueError('only the grouped proposal audit can be built separately')
    export = export.resolve()
    original = export / 'SubProcesses'
    # Keep all relative links between channels, modules and loop resources.
    if export in out.resolve().parents or out.exists():
        raise ValueError('use a fresh destination outside the original export')
    names = [line.split() for line in (original / 'nevents_unweighted').read_text().splitlines()]
    channels = {Path(path).parent: int(n) for path, n, *_ in names if int(n)}
    if not channels or any(p.is_absolute() or '..' in p.parts for p in channels):
        raise ValueError('missing channels or unexpected channel layout')
    settings = (export/'Cards/FKS_params.dat').read_text()
    def enabled(key):
        return re.search(rf'(?im)^\s*#{key}\s+\.?t', settings)

    if re.search(r'(?im)^#MCSFoldCopies\s+[2-9]', settings):
        raise ValueError('use s_copy_audit.dat for conditional S folding')
    if (not enabled('MCExplicitKLSum') or not enabled('MCSubtractionAtFixedFlow')
            or enabled('SeparateFlavourConfigurations')
            or (not totals_only and enabled('MCSumHistoryFlows'))):
        raise ValueError('expected fixed-flow KL sum with joint flavour rows')
    dest = out/'replay'
    shutil.copytree(export, dest, symlinks=True)
    private = dest/'SubProcesses'
    for name in ('driver_mintMC.f', 'deltar_mint.f', 'fks_singular.f', 'cuts.f'):
        if (private / name).resolve().parent != private.resolve():
            raise ValueError('expected local source files')
    if enabled('MCGroupHistoryRows') and not totals_only:
        instrument(private, proposals, totals_only, grouped=True)
    else:
        instrument(private, proposals, totals_only)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MG7_MINT_AUDIT='0')
    env.pop('MG7_MC_DECISIONS', None)

    def build(proc):
        folder = private/proc
        if not folder.resolve().is_relative_to(private.resolve()):
            raise ValueError('process outside private copy')
        with (folder/'trace_build.log').open('w') as log:
            subprocess.run(['make', '-j2', '--eval=fks_singular.o cuts.o: deltar_mint.o',
                            'madevent_mintMC'], cwd=folder, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def generate(p):
        folder = private/p
        if not folder.resolve().is_relative_to(private.resolve()):
            raise ValueError('channel outside private copy')
        target = folder/'events.lhe'
        target.unlink()
        inputs = folder/'sign_borns.dat'
        pairs = folder/'sign_pairs.dat'
        for output in (inputs, pairs, folder/'sign_trace.dat'):
            output.unlink(missing_ok=True)
        request = (folder/'input_app.txt').read_text()
        lines = request.splitlines()
        if [lines[i].split()[0] for i in (7, 9, 10)] != ['2', 'all', '1']:
            raise ValueError(f'expected a full scalar step-2 channel, got {p}')
        with (folder/'trace_run.log').open('w') as log:
            subprocess.run(['../madevent_mintMC'], cwd=folder, env=env, input=request,
                           stdout=log, stderr=subprocess.STDOUT, text=True, check=True)
        # The cut observer is scalar and must never span a suspended lane.
        activity = re.findall(r'Native MINT mode/draws/calibration/cohorts/max-cohort\s+'
                              r'2\s+\d+\s+\d+\s+(\d+)\s+(\d+)',
                              (folder/'trace_run.log').read_text())
        if activity != [('0', '0')]:
            raise ValueError(f'{p}: cannot confirm scalar event generation')
        old, new = list(records(original/p/'events.lhe')), list(records(target))
        if len(old) != channels[p] or old != new:
            raise AssertionError(f'{p}: changed LHE events or count')
        if proposals:
            trials = np.loadtxt(folder/'sign_proposals.dat', ndmin=2)
            audit = np.loadtxt(original/p/'mint_audit.dat', ndmin=2)
            hits = trials[trials[:, 1] == 1]
            if not np.array_equal(hits[:, (0, 2)], audit):
                raise ValueError(f'{p}: proposal observer changed stream or bound ratio')
            if totals_only:
                print(p, len(new), 'matched', flush=True)
                return
        data = np.loadtxt(folder/'sign_trace.dat', ndmin=2)
        if data.shape != (len(new), len(FIELDS+CUT_FIELDS)) or not np.isfinite(data).all():
            raise AssertionError(f'{p}: bad event trace')
        probes = []
        if inputs.exists():
            for line in inputs.read_text().splitlines():
                index, body = line.split(maxsplit=1)
                probes.append(f'{new[int(index)-1].hex()} {body}')
        partners = np.empty((0, 4))
        if pairs.exists():
            partners = np.loadtxt(pairs, ndmin=2)
            if not np.isfinite(partners).all() or not (
                    (partners[:, 0] >= 1) & (partners[:, 0] <= len(new))
                    & (partners[:, 0] == np.floor(partners[:, 0]))).all():
                raise AssertionError('invalid partner event number')
        print(p, len(new), 'matched', flush=True)
        return data, new, probes, partners

    with ThreadPoolExecutor(max_workers=jobs) as workers:
        list(workers.map(build, sorted({p.parent for p in channels})))
        if build_only:
            return
        results = list(workers.map(generate, channels))
    if totals_only:
        return
    data = np.concatenate([v[0] for v in results], axis=0)
    hashes = [h for _, keys, _, _ in results for h in keys]
    probes = [row for _, _, lines, _ in results for row in lines]
    if probes:
        (out/'hard_borns.dat').write_text('\n'.join(probes)+'\n')
        # Leading fields are hash, n, seed, beam energies, start, k,
        # threshold, trial pt, S/pool, Born/pool. S > 0 iff H < 0.
        negatives = [row for row in probes if float(row.split()[9]) > 0]
        (out/'negative_borns.dat').write_text(''.join(row+'\n' for row in negatives))
    offset = 0
    for _, keys, _, pairs in results:
        pairs[:, 0] += offset - 1
        offset += len(keys)
    partners = np.concatenate([v[3] for v in results], axis=0)
    if len(partners):
        np.savez_compressed(out/'partners.npz', row=partners[:, 0].astype(int),
                            kt=partners[:, 1], q=partners[:, 2], amount=partners[:, 3])
    if len(set(hashes)) != len(hashes):
        raise AssertionError('ambiguous event fingerprints')
    np.savez_compressed(out/'trace.npz', digest=np.array(hashes, dtype='V24'),
                        **dict(zip(FIELDS+CUT_FIELDS, data.T, strict=True)))
    print('total', len(hashes), 'event fingerprint',
          hashlib.sha256(b''.join(hashes)).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('export', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--proposals', action='store_true', help='also trace all generation attempts, requires MG7_MINT_AUDIT archives')
    p.add_argument('--totals-only', action='store_true', help='only trace proposal masses, without individual signs or cut flags')
    args = p.parse_args()
    replay(args.export, args.out.resolve(), args.jobs, args.proposals, args.totals_only)
