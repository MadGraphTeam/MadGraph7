#!/usr/bin/env python3
"""Regenerate the signed differential comparisons in the Δr note."""
from collections import defaultdict
from functools import lru_cache

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter, MaxNLocator
from first_infrared import get, save, NAVY, TEAL, RUST, BLUE, PURPLE, np, plt

PROC = ('dy', 'higgs', 'top', 'jet')
NAMES = ('Drell–Yan', 'Gluon fusion', 'Top pair', 'Drell–Yan + jet')
LEGEND = (('MC@NLO', RUST), ('Δ', BLUE), ('Δ + folds', BLUE),
          ('Δr', TEAL), ('Δr + folds', TEAL))
STYLE = ('-', (0, (3, 1.8)), '-', (0, (3, 1.8)), '-')
GRAY = '#738697'


def methods(p):
    native = '_nlo' if p in ('dy', 'jet') else '_standard'
    return [p+t for t in (native, '_base', '_match', '_dr', '_anchor')]


@lru_cache(None)
def index(prefix):
    src = defaultdict(list)
    for r in get(prefix+'_bins'):
        src[r['tag'], r['stage'], r['var']].append(r)
    return src


def spectrum(tag, variable, start, stop, *, prefix='dist', stage='PS', last=None):
    """Select contiguous, finite-width bins. Give overflows explicit display widths."""
    rows = [r for r in index(prefix)[tag, stage, variable] if
            start <= float(r['low']) < stop and (last is not None or np.isfinite(float(r['high'])))]
    if not rows:
        raise ValueError((tag, variable, start, stop))
    lo, hi, sig, err = np.array([[float(r[k]) for r in rows]
                                 for k in ('low', 'high', 'pb', 'se_pb')])
    assert np.all(hi[:-1] == lo[1:]) and np.all(np.isfinite(sig + err))
    if last is not None and np.isinf(hi[-1]):
        hi[-1] = last
    assert (hi > lo).all()
    return np.r_[lo, hi[-1]], sig, err


def ratio(value, sigma, ref, err):
    """Independent samples. Omit ratios with an empty or non-positive reference."""
    denom = np.where(ref > 0., ref, np.nan)
    q = value / denom
    return q, np.hypot(sigma, q * err) / denom


def axis_pair(fig, slot, title, col, xlabel, edges, *, logx=True, logy=True,
              ylim=None, ticks=None, ratios=None, tag=None, density=None):
    a, b = slot.subgridspec(2, 1, height_ratios=(2, 1), hspace=.065)
    top = fig.add_subplot(a)
    bot = fig.add_subplot(b, sharex=top)
    top.set_title(title, loc='left', fontsize=9.8, pad=5)
    if tag:
        top.set_title(tag, loc='right', fontsize=8.1, color=GRAY, weight='normal', pad=5)
    if logy:
        top.set_yscale('log')
    else:
        top.yaxis.set_major_locator(MaxNLocator(4))
    if logx:
        bot.set_xscale('log')
    if ticks is not None:
        bot.xaxis.set_major_locator(FixedLocator(ticks))
        bot.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
        bot.xaxis.set_minor_locator(NullLocator())
    if ratios is not None:
        bot.set_ylim(*ratios[:2])
        if len(ratios) > 2:
            bot.set_yticks(ratios[2])
        else:
            bot.yaxis.set_major_locator(MaxNLocator(3))
    top.tick_params(labelbottom=False, bottom=False, which='both')
    for ax in (top, bot):
        ax.grid(axis='y')
        ax.tick_params(labelsize=7.8, pad=2.5)
        ax.set_xlim(edges[0], edges[-1])
        ax.yaxis.set_minor_locator(NullLocator())
    if ylim:
        top.set_ylim(*ylim)
    bot.axhline(1., color=BLUE, lw=1)
    for ax, label in zip((top, bot), (density or 'pb / bin', 'Ratio to Δ')):
        if col == 0:
            ax.set_ylabel(label, fontsize=8.5, labelpad=3)
    bot.set_xlabel(xlabel, fontsize=8.5, labelpad=2)
    return top, bot


def frame(items, height=6.24, gap=.41, left=.098, width=.222):
    fig = plt.figure(figsize=(6.85, height))
    grid = fig.add_gridspec(2, 2, top=.893, bottom=.079, left=left,
                            right=.98, hspace=gap, wspace=width)
    fig.legend(handles=items, ncol=len(items), loc='upper center', bbox_to_anchor=(.51, .997),
               fontsize=8.4, columnspacing=1.55, handlelength=2.2, handletextpad=.52)
    return fig, list(grid)


def step(ax, x, y, color, lw=1.35, ls='-', alpha=1., logy=False, **kwargs):
    values = np.where(y > 0, y, np.nan) if logy else y
    return ax.stairs(values, x, baseline=None, color=color, linewidth=lw, ls=ls, alpha=alpha,
                     **kwargs)


def bars(ax, x, y, err, color=TEAL, mark='o', offset=.5, logx=True):
    centers = (x[1:]**offset * x[:-1]**(1.-offset) if logx else
               offset*x[1:] + (1.-offset)*x[:-1])
    ax.errorbar(centers, y, yerr=err, linestyle='', fmt=mark, color=color,
                ms=2.6, capsize=0, elinewidth=.84, mew=.6,
                markerfacecolor=color if mark == 'o' else 'white', zorder=5)


def central_spectra(name, plots, tag=True):
    legend = [Line2D([], [], color=LEGEND[j][1], lw=1.45, ls=STYLE[j],
                     marker=m, markersize=3.4, mfc='white' if j == 0 else LEGEND[j][1],
                     label=LEGEND[j][0]) for j, m in ((0, 's'), (2, ''), (4, 'o'))]
    fig, slots = frame(legend)
    for i, (proc, var, lo, hi, title, xlabel, spec) in enumerate(plots):
        rows = [spectrum(t, var, lo, hi, last=1 if var == 'cos_cs' else None)
                for t in methods(proc)]
        x, ref, err = rows[2]
        assert all(np.array_equal(r[0], x) for r in rows)
        logx, logy = spec.get('logx', True), spec.get('logy', True)
        title2 = None
        if tag:
            r, = [r for r in get('dist_tests') if r['tag']==proc+'_anchor' and r['var']==var]
            title2 = f"χ² = {float(r['chi2']):.1f} / {r['rank']}"
        upper, lower = axis_pair(fig, slots[i], title, i%2, xlabel, x, tag=title2, **spec)
        for j in (2, 4, 0):
            _, y, dy = rows[j]
            height = y/np.diff(x) if spec.get('density') else y
            step(upper, x, height, LEGEND[j][1], (1.65 if j in (2, 4) else .84), STYLE[j],
                 alpha=.96 if j in (2, 4) else .8, logy=logy)
        if not logy:
            upper.set_ylim(bottom=0)
        for j, m, pos in ((0, 's', .36), (4, 'o', .64)):
            _, y, dy = rows[j]
            q, e = ratio(y, dy, ref, err)
            bars(lower, x, q, e, LEGEND[j][1], m, pos, logx)
    save(fig, name)


def recoil():
    labels = (r'$p_T(\ell^+\ell^-)$  [GeV]', r'$p_T(H)$  [GeV]',
              r'$p_T(t\bar t)$  [GeV]', r'$p_T(\ell^+\ell^-+j_1)$  [GeV]')
    plots = []
    for i, p in enumerate(PROC):
        a = .25
        b = (203., 406., 512., 203.)[i]
        ticks = [x for x in (.3, 1, 3, 10, 30, 100, 300) if a <= x < b]
        ylim = ((.14, 1.61, [.5, 1, 1.5]), (.15, 1.96, [.5, 1, 1.5]),
                (.33, 3., [.5, 1., 2., 3.]), (.45, 2.37, [.5, 1, 1.5, 2]))[i]
        plots.append((p, 'born_pt', a, b, NAMES[i], labels[i], dict(ticks=ticks, ratios=ylim)))
    central_spectra('born_pt', plots)


def rapidity():
    labels = (r'$|y(\ell^+\ell^-)|$', r'$|y(H)|$', r'$|y(t\bar t)|$', r'$|y(\ell^+\ell^-)|$')
    plots = []
    for i, (p, var) in enumerate(zip(PROC, ('ll_absy', 'h_absy', 'tt_absy', 'll_absy'))):
        hi = (3.5, 3.5, 2.5, 3.5)[i]
        d = (.10, .10, .10, .20)[i]
        options = dict(logx=False, logy=False, density=r'$d\sigma/d|y|$  [pb]', ticks=np.arange(0, hi+.01, .5),
                       ratios=(1-d, 1+d, [1-.5*d, 1., 1+.5*d]))
        plots.append((p, var, 0., hi, NAMES[i], labels[i], options))
    central_spectra('rapidity', plots, tag=True)


def hard():
    mass = r'$d\sigma/dm$ [pb/GeV]'
    pts = r'$d\sigma/dp_T$ [pb/GeV]'
    central_spectra('hard', [
        ('dy', 'll_m', 60, 150, 'Drell–Yan', r'$m_{\ell\ell}$  [GeV]',
         dict(logx=False, ticks=[60, 80, 100, 120, 140], density=mass,
              ratios=(.72, 1.28, [.8, 1, 1.2]))),
        ('dy', 'cos_cs', -1, 1, 'Drell–Yan', r'$\cos\theta_{\rm CS}$',
         dict(logx=False, logy=False, ticks=[-1, -.5, 0, .5, 1],
              density=r'$d\sigma/d\cos\theta_{\rm CS}$ [pb]', ratios=(.9, 1.1, [.95, 1, 1.05]))),
        ('top', 'tt_m', 346, 1500, 'Top pair', r'$m_{t\bar t}$  [GeV]',
         dict(ticks=[350, 500, 700, 1000, 1400], density=mass,
              ratios=(.68, 1.23, [.8, 1, 1.2]))),
        ('top', 't_pt', 0, 500, 'Top quark', r'$p_T(t)$  [GeV]',
         dict(logx=False, ticks=[0, 100, 200, 300, 400, 500], density=pts,
              ratios=(.68, 1.23, [.8, 1, 1.2])))], tag=True)


def classes(singlets=False):
    """Paper-style LHE event magnitudes and the inclusive showered spectrum."""
    rows = get('dist_signs')
    records = [(NAVY, '-', 'Showered total'), (TEAL, '-', 'H⁺ or W⁺'),
               (RUST, '--', '|H⁻| or |W⁻|'), (BLUE, '-', 'S⁺ or S₀⁺'),
               (PURPLE, '--', '|S⁻| or |S₀⁻|'), ('#aa7b20', '-', 'F⁺')]
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.83))
    fig.subplots_adjust(left=.101, right=.977, top=.887, bottom=.085, hspace=.46, wspace=.202)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.5, ls=ls, label=t if not k else 'LHE '+t)
                        for k, (c, ls, t) in enumerate(records)],
               ncol=6, bbox_to_anchor=(.525, 1.), loc='upper center',
               handlelength=1.22, handletextpad=.4, columnspacing=.95, fontsize=7.38)
    specs = (('dy', 'll_pt', 0, 170, [0, 5, 10, 30, 80, 150], 10,
              (1.e-4, 2600), r'$p_T(\ell^+\ell^-)$  [GeV]'),
             ('jet', 'j2_pt', 10, 130, [10, 20, 30, 50, 80, 130], 0,
              (1.e-4, 28), r'$p_T(j_2)$  [GeV]')) if singlets else (
             ('top', 'tt_pt', 0, 250, [0, 10, 20, 50, 100, 200], 20,
              (.00015, 300), r'$p_T(t\bar t)$  [GeV]'),
             ('top', 'tt_m', 346, 1500, [350, 500, 700, 1000, 1400], 0,
              (.000015, 6), r'$m_{t\bar t}$  [GeV]'))
    for i, (p, var, lo, hi, ticks, lin, yr, label) in enumerate(specs):
        for j, (tag, kind) in enumerate(((p+'_match', 'Δ'), (p+'_anchor', 'Δr'))):
            ax = axes[i, j]
            x, y, _ = spectrum(tag, var, lo, hi)
            w = np.diff(x)
            if lin:
                ax.set_xscale('symlog', linthresh=lin, linscale=.65)
                ax.axvline(lin, ls=':', color=GRAY, lw=.85)
            else:
                ax.set_xscale('log')
            ax.set_ylim(*yr)
            ax.set_xlabel(label)
            ax.set_title(NAMES[PROC.index(p)]+'  /  '+kind+' + folds', loc='left', pad=6, fontsize=9.8)
            ax.set_yscale('log')
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
            ax.set_xlim(x[0], x[-1])
            ax.grid(axis='y')
            ax.tick_params(labelsize=7.8)
            if j == 0:
                ax.set_ylabel('pb / GeV')
            step(ax, x, y/w, NAVY, lw=2.0, logy=True)
            match = [r for r in rows if r['tag']==tag and r['stage']=='LHE'
                     and r['var']==var and lo<=float(r['low'])<hi]
            for n, (cls, sign) in enumerate((('W' if j else 'H', 1), ('W' if j else 'H', -1),
                                            ('S0' if j else 'S', 1), ('S0' if j else 'S', -1),
                                            ('F', 1)), 1):
                if n == 5 and not j:
                    continue
                c, ls, _ = records[n]
                vals = [r for r in match if r['cls']==cls and int(r['sign'])==sign]
                assert [float(r['low']) for r in vals] == list(x[:-1])
                h = np.array([abs(float(r['pb'])) for r in vals])/w
                step(ax, x, h, c, lw=1.35 if sign>0 else 1.18, ls=ls, logy=True)
                if n in (2, 4) or (n == 3 and j):
                    k = h>0
                    ax.plot(((x[1:]+x[:-1])/2)[k], h[k], 'o' if n==2 else 's',
                            color=c, ms=3.6, mew=0)
            assert sum(int(r['n']) for r in match if r['cls']=='F' and r['sign']=='-1') == 0
    save(fig, 'dy_classes' if singlets else 'top_classes')


def dy_classes():
    classes(singlets=True)


def jetcut():
    """Two generation cuts. Always divide the matched methods at the same cut."""
    curves = [('dist', 'jet_match', 'jet_anchor', '30', BLUE, TEAL, '-'),
              ('lower', 'jet_ref20', 'jet_cut20', '20', PURPLE, RUST, '--')]
    items = [Line2D([], [], color=c, ls=s, lw=1.5, label=t+'  ·  '+name+' GeV')
             for _, _, _, name, a, b, s in curves for t, c in (('Δ', a), ('Δr', b))]
    fig, slots = frame(items, height=5.92, gap=.44, left=.105, width=.235)
    settings = [
        ('j1_pt', 'Leading jet', r'$p_T(j_1)$  [GeV]', 25., 130., [30, 40, 60, 90, 120]),
        ('j2_pt', 'Second jet', r'$p_T(j_2)$  [GeV]', 10., 100., [10, 20, 30, 50, 80]),
        ('llj1_pt', 'Recoil', r'$p_T(\ell\ell+j_1)$  [GeV]', 0., 50., np.arange(0, 51, 10)),
        ('llj1_dphi', 'Azimuth', r'$\Delta\phi(\ell\ell,j_1)$  [rad]', 2.5, 3.15,
         [2.5, 2.7, 2.9, 3.1])]
    for i, (key, title, label, lo, hi, ticks) in enumerate(settings):
        for j, (pref, tag0, tag1, _, col0, col1, ls) in enumerate(curves):
            axis = dict(prefix=pref, last=np.pi if i==3 else None)
            x, ref, se = spectrum(tag0, key, lo, hi, **axis)
            xx, y, dy = spectrum(tag1, key, lo, hi, **axis)
            assert np.array_equal(x, xx)
            if j==0:
                a, b = axis_pair(fig, slots[i], title, i%2, label, x, logx=i<2, ticks=ticks,
                                 ratios=(.58, 1.42, [.7, 1., 1.3]), density='pb / GeV')
                if i==3:
                    a.set_ylabel('pb / rad')
                if i==0:
                    for ax in (a, b):
                        ax.axvspan(25, 30, color='#f7ebe4', zorder=-1)
            step(a, x, ref/np.diff(x), col0, 1.55, ls)
            step(a, x, y/np.diff(x), col1, 1.2, ls)
            r, e = ratio(y, dy, ref, se)
            bars(b, x, r, e, col1, 'so'[1-j], (.36,.64)[j], i<2)
    save(fig, 'jet_boundary')


def fill(ax, x, low, high, **kw):
    ax.fill_between(x, np.r_[low,low[-1]], np.r_[high,high[-1]], step='post', **kw)


def jets(rank):
    """Absolute predictions and the range of separately matched Δ runs."""
    key = f'j{rank}_pt'
    shade = '#d4e5ef'
    legend = [Line2D([], [], color=BLUE, lw=1.5, label='Δ + folding'),
              Line2D([], [], color=TEAL, lw=1.5, label='Δr + folding'),
              Patch(facecolor=shade, label='Δ starting-scale range  (½, 1, 2)')]
    fig, slots = frame(legend, height=6.08, left=.099, width=.235)
    for i, p in enumerate(PROC):
        lo = 25 if p == 'jet' and rank==1 else 10
        hi = ((170, 170, 230, 170) if rank==1 else (80, 100, 130, 130))[i]
        x, ref, se = spectrum(p+'_match', key, lo, hi)
        _, test, err = spectrum(p+'_anchor', key, lo, hi)
        start = [spectrum(p+'_'+s, key, lo, hi, prefix='start') for s in ('lo','match','hi')]
        assert all(np.array_equal(x, v[0]) for v in start) and np.array_equal(start[1][1],ref)
        ranges = np.array([q[1] for q in start])
        bottom, top = ranges.min(axis=0), ranges.max(axis=0)
        # Show the sampling errors on both varied predictions separately,
        # including their common central denominator in the lower panel.
        bounds = [ratio(start[k][1], start[k][2], ref, se) for k in (0, 2)]
        ticks = [k for k in [10, 20, 30, 50, 80, 130, 200] if lo<=k<=hi]
        low = min(.73, .965*min(np.min(v-s) for v, s in bounds))
        high = max(1.27, 1.04*max(np.max(v+s) for v, s in bounds))
        spec = dict(logx=True, ticks=ticks, density=r'$d\sigma/dp_T$ [pb/GeV]',
                    ratios=(low, high, [v for v in (.5, .75, 1., 1.25, 1.5, 1.75, 2.)
                                       if low<v<high and not (high>1.7 and v in (1.25,1.75))]))
        a, b = axis_pair(fig, slots[i], NAMES[i], i%2, rf'$p_T(j_{rank})$  [GeV]', x, **spec)
        if lo==25:
            for ax in (a,b):
                ax.axvline(30., ls=':', color=GRAY, lw=1.)
        w = np.diff(x)
        fill(a, x, bottom/w, top/w, color=shade)
        step(a, x, ref/w, BLUE, lw=1.6)
        step(a, x, test/w, TEAL, lw=1.35)
        fill(b, x, bottom/ref, top/ref, color=shade)
        for k, pos, (v, s) in zip((0, 2), (.23, .77), bounds):
            xx = x[:-1]**(1.-pos)*x[1:]**pos
            for ax, y, dy in ((a, start[k][1]/w, start[k][2]/w), (b, v, s)):
                ax.errorbar(xx, y, dy, fmt='none', ecolor=BLUE, capsize=1.05,
                            elinewidth=.62, capthick=.62, alpha=.81)
        step(b, x, np.ones_like(ref), BLUE, lw=1.)
        r, e = ratio(test, err, ref, se)
        assert min(r)>=low and max(r)<=high
        bars(b, x, r, e)
    save(fig, 'jet'+str(rank))


def excess():
    """Cross section with each additional jet counted after the first."""
    thresholds = [10, 20, 30, 50, 100]
    rows = get('dist_extra')
    weak = get('weak_extra')
    controls = get('weak_extra_tests')
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.84))
    fig.subplots_adjust(left=.1, right=.979, top=.882, bottom=.1, wspace=.235, hspace=.54)
    legend = [Line2D([], [], lw=1.4, color=c, label=n, marker=m,
                     markerfacecolor=c if m=='o' else 'white', markersize=3.5)
              for n, m, c in [('Δ + folding', 's', BLUE), ('Δr + folding', 'o', TEAL)]]
    fig.legend(handles=legend, ncol=2, loc='upper center', bbox_to_anchor=(.525,1.))
    for i, (p, ax) in enumerate(zip(PROC, axes.ravel())):
        ax.set_title(NAMES[i], loc='left', fontsize=9.7, pad=5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(thresholds, labels=[str(k) for k in thresholds])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=8.1)
        ax.grid(axis='y')
        ax.set_xlim(8,120)
        ax.set_xlabel('Jet threshold  [GeV]', fontsize=8.6, labelpad=2.5)
        if i%2==0:
            ax.set_ylabel('Additional jets  [pb]')
        for suffix, offset, col, sym in [('match',.968,BLUE,'s'),('anchor',1.032,TEAL,'o')]:
            t = p+'_'+suffix
            a = [r for r in rows if r['tag']==t and r['observable']=='further']
            assert [int(r['pt']) for r in a] == thresholds
            xs = np.array(thresholds)*offset
            ys = np.array([float(r['pb']) for r in a])
            es = np.array([float(r['se_pb']) for r in a])
            assert np.min(ys-es) > 0.
            ax.errorbar(xs, ys, yerr=es, color=col, lw=1.35, marker=sym, ms=4,
                        mfc=col if sym=='o' else 'white', capsize=1.8, elinewidth=.94)
    save(fig, 'extra')
    available = [p for p in PROC if any(r['process']==p and r['mode']=='3-0'
                and r['degree']=='1' and r['observable']=='further' for r in controls)]
    n = len(available)
    fig, axes = plt.subplots(2, n, figsize=(6.85,4.57))
    fig.subplots_adjust(left=.107, right=.983, top=.88, bottom=.12, wspace=.35, hspace=.39)
    for i, p in enumerate(available):
        axes[0,i].set_title(NAMES[PROC.index(p)], fontsize=9.35, pad=7)
        b = axes[1,i]
        for m, col, mark in [('0', BLUE, 's'), ('3', TEAL, 'o')]:
            r = [r for r in weak if r['process']==p and str(r['mode'])==m and r['observable']=='further']
            x, y, e = np.array([[float(u[k]) for u in r] for k in ('lam','scaled_pb','scaled_se_pb')])
            a = axes[0,i]
            a.errorbar(x,y,yerr=e,color=col,ls='',marker=mark,mfc=col if m=='3' else 'white',
                       ms=4,capthick=.8,capsize=1.7,elinewidth=1)
            test, = [t for t in controls if t['process']==p and t['observable']=='further'
                     and t['mode']==m and t['degree']=='1']
            a.plot([0.,.25],float(test['intercept_pb'])+np.array([0.,.25])*float(test['slope_pb']),
                   color=col,lw=1.15)
        for obs,col,marker in (('at_least_one', RUST, 's'),('further', TEAL,'o')):
            levels = [{float(r['lam']): (float(r['scaled_pb']), float(r['scaled_se_pb']))
                       for r in weak if r['process']==p and str(r['mode'])==m and r['observable']==obs}
                      for m in ('0','3')]
            xs = sorted(levels[0].keys() & levels[1].keys())
            y = [levels[1][x][0]-levels[0][x][0] for x in xs]
            err = [np.hypot(levels[0][x][1], levels[1][x][1]) for x in xs]
            b.errorbar(xs,y,yerr=err,color=col,ms=3.9,marker=marker,lw=0,elinewidth=1.,
                       mfc=col if marker=='o' else 'white',capsize=1.5)
            test, = [t for t in controls if t['process']==p and t['observable']==obs and
                     t['mode']=='3-0' and t['degree']=='1']
            v = float(test['intercept_pb'])
            b.plot([0.,.25],[v,v+.25*float(test['slope_pb'])],color=col,lw=1.05)
            b.errorbar(0.,v,yerr=float(test['error_pb']),marker='D',ms=3.9,mfc='white',
                       color=col,lw=1.,capsize=2.)
        for j, ax in enumerate((axes[0,i],b)):
            ax.grid(axis='y')
            ax.tick_params(labelsize=7.6, pad=2)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xticks([0.,.125,.25], labels=['0','⅛','¼'])
            ax.set_xlim(-.018,.269)
            ax.axhline(0., color=GRAY, lw=.85, ls=':')
            if not i:
                ax.set_ylabel(('Scaled rate [pb]', 'Scaled Δr − Δ [pb]')[j], fontsize=8.2)
        b.set_xlabel(r'Coupling scale  $\lambda$',fontsize=8.3,labelpad=2)
    save(fig, 'extra_limit')


def survival_data(p, subset='all'):
    data = [r for r in get('survival') if r['process'] == p and r['subset'] == subset]
    return {k: np.asarray([float(r[k]) for r in data]) for k in list(data[0])[2:]}


def paired():
    fig, axs = plt.subplots(2, 3, figsize=(8.1, 4.46), sharex=True,
                            gridspec_kw={'height_ratios': [1.5, 1]})
    fig.subplots_adjust(left=.079, right=.984, wspace=.29, hspace=.13, top=.818, bottom=.117)
    curves = [('py_t', 'Pythia  ·  Born start', NAVY, '-'),
              ('t', 'MG  ·  no ISR damping', RUST, (0, (3., 1.8))),
              ('damp', 'MG  ·  damped', PURPLE, (0, (1.5, 1.25))),
              ('shower_damp', 'Damped + continuation', TEAL, '-')]
    for j, p in enumerate(PROC[:3]):
        d = survival_data(p)
        a, b = axs[:, j]
        a.set_title(f"{NAMES[j]}   ·   {int(d['n'][0]):,}", fontsize=9.8)
        a.set_yscale('log')
        a.set_ylim((.011, 2e-6, 1.5e-4)[j], 1.20)
        for ax in (a, b):
            ax.set_xscale('symlog', linthresh=1, linscale=.65)
            ax.set_xlim(0, 110.)
            ax.set_xticks([0, 1, 2, 5, 10, 30, 100], ['0', '1', '2', '5', '10', '30', '100'])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.axvspan(0., 1., color='#eef2f5', ec='none', zorder=-5)
            ax.axvline(1., color=GRAY, lw=.7, ls=':')
            ax.tick_params(labelsize=8.1, pad=2.5)
            ax.grid(axis='y')
        x = d['t_GeV']
        for key, _, col, style in curves:
            ax = a
            y, e = d[key], d[key+'_se']
            ax.plot(x, y, color=col, lw=1.4, ls=style, zorder=4 if key=='py_t' else 3,
                    marker='o' if key=='py_t' else None, ms=2.6, mew=.35, mfc='white')
            ax.fill_between(x, y-e, y+e, color=col, alpha=.13, lw=0)
        b.axhline(0., color=NAVY, lw=.7)
        y, e = 100*d['change_damp'], 100*d['change_damp_se']
        b.errorbar(x, y, yerr=e, color=TEAL, fmt='o-', ms=2.8, lw=1., capsize=1.7)
        b.set_ylim(*[(-.45, 2.5), (-1.65, .95), (-.85, 6.4)][j])
        b.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        b.set_xlabel(r'Evolution $p_T$  [GeV]')
    axs[0, 0].set_ylabel('No emission above scale')
    axs[1, 0].set_ylabel('Difference  [pp]')
    fig.legend([Line2D([], [], color=c, lw=1.6, linestyle=style) for _, _, c, style in curves],
               [s for _, s, _, _ in curves], loc='upper center', ncol=4, columnspacing=1.6,
               handlelength=2.25, bbox_to_anchor=(.52, 1.), fontsize=8.3)
    save(fig, 'paired')


def restart():
    fig, axs = plt.subplots(1, 3, figsize=(8.1, 2.5))
    fig.subplots_adjust(left=.082, right=.984, wspace=.36, top=.745, bottom=.196)
    lines = [('rate_part', 'Survival to the boundary', RUST, 's'),
             ('restart_part', 'Conditional restart', BLUE, 'o'),
             ('change_damp', 'Sum', TEAL, 'D')]
    for j, (ax, p) in enumerate(zip(axs, PROC)):
        d = survival_data(p)
        mask = d['t_GeV'] <= 1.
        x = d['t_GeV'][mask]
        ax.set_title(NAMES[j], fontsize=9.8, pad=5)
        ax.grid(axis='y')
        ax.axhline(0., color=NAVY, lw=.75, label='_zero')
        for k, (key, name, col, marker) in enumerate(lines):
            ax.errorbar(x+.011*(k-1), 100*d[key][mask], yerr=100*d[key+'_se'][mask],
                        color=col, ecolor=col, ms=3., marker=marker,
                        mfc=col if k==2 else 'white', lw=1.1, elinewidth=.85, capsize=1.6,
                        label=name)
        ax.set_xlabel(r'Evolution $p_T$  [GeV]')
        ax.set_xlim(-.045, 1.045)
        ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=8.2, pad=2.5)
    axs[0].set_ylabel('Difference  [pp]')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=3,
               bbox_to_anchor=(.52, 1.025), fontsize=8.5)
    save(fig, 'restart')


def selectrows(rows, **kw):
    return [r for r in rows if all(r[key] == str(val) for key, val in kw.items())]


def arr(rows, k):
    return np.array([float(r[k]) for r in rows])


def power_test():
    rows = get('weighted_bins')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 2.91))
    fig.subplots_adjust(left=.109, right=.98, wspace=.35, bottom=.224, top=.795)
    a.set_title('Matching correction by recoil bin', loc='left', fontsize=9.4)
    b.set_title('One extra power removed', loc='left', fontsize=9.4)
    for ax in a, b:
        ax.set_xscale('log', base=2)
        ax.set_xticks(2.**-np.arange(2, 7), ['1/4', '1/8', '1/16', '1/32', '1/64'])
        ax.set_xlim(.013, .294)
        ax.set_xlabel('Coupling multiplier  λ', labelpad=3.)
        ax.grid(axis='y')
        ax.tick_params(labelsize=8)
    a.set_yscale('log')
    for t, label, col, shape in zip([30, 50, 75, 100], ['30–50', '50–75', '75–100', '≥100 GeV'],
                                    [TEAL, BLUE, PURPLE, RUST], 'os^D'):
        vals = selectrows(rows, spectrum='hard', low=t)
        x = arr(vals, 'lam')
        y = arr(vals, 'rem') / arr(vals, 'tree')
        e = arr(vals, 'rem_se') / arr(vals, 'tree')
        a.plot(x, x*y[-1]/x[-1], ls=(0, (3, 2)), color=col, lw=1.1)
        a.errorbar(x, y, yerr=e, fmt=shape, ms=3.7, color=col, lw=1, label=label)
    a.set_ylabel('Correction / tree coefficient')
    a.yaxis.set_minor_locator(NullLocator())
    a.set_ylim(2.0e-5, .245)
    vals = selectrows(rows, spectrum='cuts', low=30)
    b.errorbar(arr(vals, 'lam'), arr(vals, 'coef'), yerr=arr(vals, 'coef_se'),
               fmt='o-', ms=4., color=NAVY, capsize=2.6, lw=1.32)
    b.set_ylim(2.81, 2.99)
    b.set_ylabel('Correction / λ  [pb]')
    b.text(.96, .89, r'$p_\mathrm{T}(H)>30$ GeV', transform=b.transAxes, color=NAVY, ha='right')
    fig.legend(*a.get_legend_handles_labels(), ncol=4, loc='upper center',
               bbox_to_anchor=(.52, 1.02), columnspacing=1.3, handletextpad=.05)
    save(fig, 'weighted')


def repeat_test():
    rows = get('replica_bins')
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.55), sharey=True)
    fig.subplots_adjust(left=.09, right=.985, wspace=.12, top=.76, bottom=.206)
    for i, (ax, k) in enumerate(zip(axs, [4, 5, 6])):
        ax.axhspan(-1., 1., color='#eaf2f4', lw=0)
        ax.axhline(0, lw=.9, color=NAVY)
        ax.axhline(-2, lw=.8, ls=':', color=GRAY)
        ax.axhline(2, lw=.8, ls=':', color=GRAY)
        ax.set_title('λ = 1/'+str(2**k), loc='left', fontsize=9.5)
        for j, (sample, color, label, marker) in enumerate(
                [('first', BLUE, 'Initial sample', 's'), ('replacement', RUST, 'Independent repeat', '^'),
                 ('both', TEAL, 'Pooled at fixed event counts', 'o')]):
            rs = selectrows(rows, sample=sample, stage='LHE', level=k)
            y = (arr(rs, 'pb')-arr(rs, 'control'))/np.hypot(arr(rs, 'se_pb'), arr(rs, 'control_se'))
            ax.scatter(np.arange(4)+.17*(j-1), y, s=19, color=color, label=label, marker=marker,
                       edgecolors='white', linewidths=.4, zorder=4)
        if not i:
            ax.set_ylabel('LHE − prediction  [s.d.]')
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(-3.4, 3.4)
        ax.set_xticks(range(4), ['30–50', '50–75', '75–100', '≥100'])
        ax.tick_params(labelsize=7.3)
    fig.text(.53, .024, 'Higgs transverse momentum  [GeV]', ha='center')
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc='upper center',
               bbox_to_anchor=(.52, 1.015), columnspacing=1.3, handletextpad=.35)
    save(fig, 'replica')


def difference_test():
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.98))
    fig.subplots_adjust(left=.087, right=.985, bottom=.19, top=.779, wspace=.31)
    rows = selectrows(get('response_bins'), start=30, mode='3-0', highest=.25, target='diff')
    for a, name, proc in zip(axes, NAMES, PROC):
        a.axhline(0, color=GRAY, ls=(0, (4, 2)), lw=.85)
        a.set_title(name, loc='left', fontsize=9.5)
        x = np.arange(4)
        vals = selectrows(rows, process=proc, degree=1)
        for j, (y, e) in enumerate(zip(arr(vals, 'prediction'), arr(vals, 'error'))):
            a.fill_between([j-.39, j+.39], y-e, y+e, color=RUST, lw=0, alpha=.25)
            a.plot([j-.39, j+.39], [y, y], lw=1.45, color=RUST)
        for deg, off, mark, col, label in ((1, -.088, 'o', TEAL, 'Linear fit'), (2, .088, 's', BLUE, 'Quadratic fit')):
            vals = selectrows(rows, process=proc, degree=deg)
            a.errorbar(x+off, arr(vals, 'intercept'), yerr=arr(vals, 'se'), fmt=mark, color=col,
                       ms=3.6, mfc=col if deg==1 else 'white', capsize=2, lw=1.05, label=label)
        a.set_xticks(range(4), ['30–50', '50–75', '75–100', '≥100'])
        a.set_xlim(-.55, 3.55)
        a.grid(axis='y')
        a.tick_params(axis='both', labelsize=7.4)
        a.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel('Δr − Δ  at  λ → 0  [pb]')
    fig.text(.54, .026, 'Recoil interval  [GeV]', ha='center')
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=RUST, lw=1.8))
    fig.legend(handles, labels+[r'Independent  $R-(H_1+B\,K_{\rm PS})$'], loc='upper center',
               ncol=3, bbox_to_anchor=(.53, 1.), columnspacing=1.55, handletextpad=.44)
    save(fig, 'response')


def convention_test():
    fig, axes = plt.subplots(1, 3, figsize=(7.58, 3.17))
    fig.subplots_adjust(left=.083, right=.982, top=.78, bottom=.20, wspace=.22)
    steps = [('p13', 'Production scan', RUST, 'o'), ('p15', 'Matched PDF set', PURPLE, '^'),
             ('p15fz', 'Frozen shower PDF', BLUE, 's'), ('common', 'Same scale in M', TEAL, 'd'),
             ('uniform', 'Uniform start', NAVY, 'x')]
    for a, name, proc in zip(axes, NAMES, PROC):
        vals = selectrows(get('response_cuts'), process=proc)
        x = arr(vals, 'cut')
        a.set_title(name, loc='left', pad=4., fontsize=9.5)
        a.axhspan(-.5, .5, lw=0, color='#eaf2f4')
        a.axhline(0, lw=.85, color=GRAY)
        for j, (key, label, col, marker) in enumerate(steps):
            a.errorbar(x*(1+.017*(j-2)), arr(vals, key+'_gap'), yerr=arr(vals, key+'_gap_se'),
                       fmt=marker+'-', color=col, capsize=1.2, lw=1.07, elinewidth=.72,
                       ms=3.45, mfc=col if j==0 else 'white', label=label)
        a.set_xscale('log')
        a.set_xlim(8, 246)
        a.set_xticks([10, 20, 30, 50, 100, 200], ['10','20','30','50','100','200'])
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.grid(axis='y')
        a.tick_params(labelsize=7.5)
    axes[0].set_ylabel(r'$(B K_{\rm PS}-M)/R$  [%]')
    fig.text(.52, .031, 'Minimum recoil  [GeV]', ha='center')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='upper center',
               bbox_to_anchor=(.52, 1.026), columnspacing=1.7, handletextpad=.45, labelspacing=.35)
    save(fig, 'conventions')


def ir_inputs():
    fig, axs = plt.subplots(2, 3, figsize=(8.1, 4.36), sharex=True)
    fig.subplots_adjust(left=.079, right=.985, wspace=.31, hspace=.19, top=.791, bottom=.117)
    cases = [('p05_minus_base', r'Pythia  ·  $p_{T0}=0.5$ GeV', RUST, 'o'),
             ('pdf15_minus_base', 'Pythia  ·  NLO PDF', BLUE, 's'),
             ('nlo_minus_base', 'Pythia  ·  NLO PDF and two loops', PURPLE, 'D'),
             ('change_damp', 'Damped MG + continuation', TEAL, 'o')]
    for j, proc in enumerate(PROC[:3]):
        d = survival_data(proc)
        top, low = axs[:, j]
        x = d['t_GeV']
        show = (x >= 1.) & (x <= 60.)
        top.set_title(NAMES[j], fontsize=9.7)
        for ax in (top, low):
            ax.set_xscale('log')
            ax.set_xlim(.9, 66.)
            ax.set_xticks([1, 2, 5, 10, 20, 50], ['1', '2', '5', '10', '20', '50'])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.axhline(0., color=NAVY, lw=.7)
            ax.tick_params(labelsize=8.1, pad=2)
            ax.grid(axis='y')
        for key, label, color, mark in cases:
            axis = low if key == 'change_damp' else top
            axis.errorbar(x[show], 100*d[key][show], yerr=100*d[key+'_se'][show],
                          fmt=mark+'-', color=color, label=label, ms=3., lw=1.2, mew=.8,
                          mfc=color if axis is low else 'white', capsize=1.7, elinewidth=.9)
        low.set_xlabel(r'Evolution $p_T$  [GeV]')
    axs[0, 0].set_ylabel('Pythia shift  [pp]')
    axs[1, 0].set_ylabel('MG − Pythia  [pp]')
    fig.legend([Line2D([], [], marker=m, lw=1.2, color=c, markersize=3.6,
                       mfc='white' if k != 'change_damp' else c) for k, _, c, m in cases],
               [s for _, s, _, _ in cases], loc='upper center', ncol=2, fontsize=8.35,
               bbox_to_anchor=(.535, 1.012), columnspacing=3., handlelength=2.2)
    save(fig, 'ir_inputs')


def beta_test():
    records, fits = get('replay_rates'), get('replay_fixed')
    fig, axs = plt.subplots(2, 3, figsize=(8.1, 4.43))
    fig.subplots_adjust(left=.077, right=.986, top=.838, bottom=.12,
                        wspace=.31, hspace=.49)
    for n, p in enumerate(PROC[:3]):
        def keep(r):
            return r['process'] == p and r['level'] == '2' and r['cut'] == '30'
        denom = float(next(r['tree'] for r in get('response_cuts')
                           if r['process'] == p and r['cut'] == '30'))
        a, b = axs[:, n]
        a.set_title(NAMES[n], fontsize=9.6)
        for axis, key, marker, color, label in (
                (a, 'regular_abs', 'o', TEAL, 'No forced conversion'),
                (a, 'forced_abs', 's', RUST, 'At least one forced conversion'),
                (b, 'net', 'o', BLUE, 'Net change, all histories')):
            data = [r for r in records if keep(r) and r['measure'] == key]
            data.sort(key=lambda r: float(r['beta']))
            x, y, err = np.array([[float(r[k]) for r in data] for k in ('beta', 'value', 'se')])
            scale = 100. / denom
            axis.errorbar(x, scale*y, yerr=scale*err, fmt=marker+('-' if axis is a else ''),
                          label=label, color=color, lw=1.05, ms=3.6, elinewidth=.9,
                          capsize=1.8, mfc=color if marker == 'o' else 'white')
        model = next(r for r in fits if keep(r) and r['measure'] == 'net' and r['degree'] == '1')
        line = np.array([0., .25])
        b.plot(line, scale*(line*float(model['slope'])+float(model['intercept'])),
               lw=1.25, color=BLUE)
        b.axhline(0, color=NAVY, lw=.65)
        a.set_xscale('log', base=2)
        a.set_yscale('log')
        a.set_xlim(2.**-15.7, .345)
        a.set_xticks(np.exp2([-15., -8., -5., -2.]), [r'$2^{-15}$', '1/256', '1/32', '1/4'])
        a.set_ylim(.00023, 20.)
        a.set_yticks([.001, .01, .1, 1., 10.], ['0.001', '0.01', '0.1', '1', '10'])
        b.set_xlim(-.012, .266)
        b.set_xticks([0., .0625, .125, .1875, .25], ['0', '1/16', '1/8', '3/16', '1/4'])
        b.yaxis.set_major_locator(MaxNLocator(4))
        b.set_xlabel(r'Shower coupling factor  $\beta$')
        for ax in (a, b):
            ax.grid(axis='y')
            ax.tick_params(labelsize=8., pad=2)
            ax.minorticks_off()
    axs[0, 0].set_ylabel('All crossings  [% of R]')
    axs[1, 0].set_ylabel('Net shift  [% of R]')
    fig.legend(loc='upper center', handles=[k for ax in axs[:, 0] for k in ax.get_legend_handles_labels()[0]],
               ncol=3, bbox_to_anchor=(.52, 1.004), handlelength=2., columnspacing=2.2, fontsize=8.4)
    save(fig, 'shower_scan')


def conversion_test():
    fig, axs = plt.subplots(1, 3, figsize=(8.1, 2.85))
    fig.subplots_adjust(left=.082, right=.984, bottom=.201, top=.756, wspace=.37)
    for n, p in enumerate(PROC[:3]):
        a = axs[n]
        a.set_title(NAMES[n], fontsize=9.6)
        rows = [r for r in get('threshold_motion') if r['process'] == p and int(r['cut']) <= 50]
        x = np.array([int(r['cut']) for r in rows])
        denom = np.array([float(next(row['tree'] for row in get('response_cuts')
                                     if row['process'] == p and row['cut'] == r['cut']))
                          for r in rows])
        for i, (key, label, marker, color) in enumerate((
                ('up', 'Into selection', '^', TEAL), ('down', 'Out of selection', 'v', RUST),
                ('net', 'Net change', 'o', BLUE))):
            v, e = np.array([[float(r[k]) for r in rows]
                             for k in (key, key+'_se')]) * (100./denom)
            a.errorbar(np.arange(len(x))+(i-1)*.21, v, yerr=e, fmt=marker, color=color, label=label,
                       ms=4., capsize=2., elinewidth=1., mfc='white' if i != 2 else color)
        a.set_xticks(np.arange(len(x)), x)
        a.set_xlim(-.55, len(x)-.45)
        a.set_xlabel(r'Recoil cut  [GeV]')
        a.axhline(0., lw=.75, color=NAVY)
        a.grid(axis='y')
        a.tick_params(labelsize=8., pad=2)
        a.yaxis.set_major_locator(MaxNLocator(5))
    axs[0].set_ylabel('Transfer  [% of R]')
    fig.legend(loc='upper center', handles=axs[0].get_legend_handles_labels()[0],
               ncol=3, bbox_to_anchor=(.52, 1.016), handlelength=2., columnspacing=3., fontsize=8.6)
    save(fig, 'thresholds')

def angular_test():
    data = get('angle_slopes')
    fig, axs = plt.subplots(2, 2, figsize=(8.1, 4.05), sharex=True,
                            gridspec_kw={'height_ratios': [2.1, 1]})
    fig.subplots_adjust(left=.101, right=.982, top=.813, bottom=.141, wspace=.225, hspace=.11)
    for j, key in enumerate(('dy','dy4')):
        top, low = axs[:, j]
        rows = [r for r in data if r['run'] == key]
        x = np.array([float(r['right'])-.25 for r in rows])
        def vec(k):
            return 1.e3*np.array([float(r[k]) for r in rows])
        top.set_title(r'$\lambda=1/%d$' % (8*2**j), loc='left', fontsize=9.8)
        top.plot(x, vec('forecast'), color=RUST, lw=1.7, label='Angular cutoff prediction')
        top.plot(x, vec('diag'), color=PURPLE, lw=1.1, ls='--', label='Same-flavour part')
        top.errorbar(x, vec('gap'), yerr=vec('gap_se'), color=TEAL, fmt='o', ms=3.6, lw=1.,
                     mec=TEAL, mfc='white', capsize=2., label='Pythia − MG')
        low.errorbar(x,vec('residual'),yerr=vec('residual_se'),
                     color=BLUE,fmt='o',ms=3.25,lw=.9,capsize=2.)
        low.set_xlabel(r'$L = \ln(Q/t)$')
        for a in (top,low):
            a.grid(axis='y')
            a.axhline(0., lw=.75, color=NAVY)
            a.set_xticks([3,4,5,6,7,8,9])
            a.set_xlim(2.94,9.56)
            a.tick_params(labelsize=8.1,pad=2)
            a.yaxis.set_major_locator(MaxNLocator(5 if a is top else 3))
            a.axvspan(5.,9.5,color=BLUE,alpha=.048)
    axs[0,0].set_ylabel(r'Slope gap  [$10^{-3}$]')
    axs[1,0].set_ylabel(r'Residual  [$10^{-3}$]')
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend([handles[i] for i in [2,0,1]],[labels[i] for i in [2,0,1]],
               loc='upper center', ncol=3, bbox_to_anchor=(.53,1.005),
               columnspacing=2.3, handlelength=2.55, fontsize=8.6)
    save(fig,'angular')


def open_window():
    fig, axs = plt.subplots(2, 2, figsize=(8.1,4.06), sharex='col',
                            gridspec_kw={'height_ratios': [2., 1.]})
    fig.subplots_adjust(left=.096, right=.983, top=.807, bottom=.14, wspace=.218, hspace=.1)
    data = get('curvature_lines')
    for j, key in enumerate(('dy','higgs')):
        a, b = axs[:, j]
        a.set_title(('Light Drell–Yan','Gluon fusion')[j], loc='left', fontsize=9.7)
        for level, marker in [(3,'o'), (4,'s')]:
            run = key+('4' if level == 4 else '')
            for source, ax, color in [('MG',a,TEAL), ('PY',a,BLUE), ('MG-PY',b,RUST)]:
                rows = [r for r in data if r['run'] == run and r['source'] == source]
                logs, value, err = np.array([[float(r[k]) for r in rows] for k in ('L','value','se')])
                if len(logs)==0:
                    raise ValueError(run)
                factor = 2.**(level-3)
                ax.errorbar(logs+.033*(level-3.5),factor*value,yerr=factor*err,
                            fmt=marker+'-',color=color,ms=3.45, mfc='white' if level == 4 else color,
                            lw=1.1, capsize=1.6,elinewidth=.97)
        for ax in (a,b):
            ax.tick_params(labelsize=8.,pad=2)
            ax.yaxis.set_major_locator(MaxNLocator(5 if ax is a else 3))
            ax.grid(axis='y')
            ax.axvspan(3.,7.5,color=TEAL,alpha=.054)
            ax.set_xticks([1,2,3,4,5,6,7]+([] if j else [8,9]))
            ax.set_xlim(.75, 7.8 if j else 9.8)
        b.axhline(0.,color=NAVY,lw=.7)
        b.set_xlabel(r'$L=\ln(Q/t)$')
    axs[0,0].set_ylabel(r'$-\ln\,\langle\Pi\rangle$')
    axs[1,0].set_ylabel('MG − Pythia')
    fig.legend([Line2D([],[],lw=1.7,color=c) for c in (TEAL,BLUE)]+[
        Line2D([],[],marker=m,color=NAVY,ms=4.,lw=0,mfc=f) for m,f in [('o',NAVY),('s','white')]],
        ['MG lists','Pythia',r'$\lambda=1/8$', r'$\lambda=1/16$  ·  exponent doubled'],
        loc='upper center', ncol=4,bbox_to_anchor=(.53,1.01),columnspacing=2.35,
        handlelength=2.,fontsize=8.6)
    save(fig,'open')


def competition():
    """Contrasts within Born draws. The cap acts on the native term."""
    data = get('competition_rates')
    fig, rows = plt.subplots(2, 2, figsize=(8.1,4.45))
    fig.subplots_adjust(left=.087, right=.983, top=.842, bottom=.125, hspace=.39, wspace=.21)
    for i, (proc, name, ax) in enumerate(zip(('dy','higgs','top','top'),
            ('Drell–Yan','Gluon fusion','Top pair','Top pair by emitting leg'),rows.flat)):
        def series(variant, measure, color, marker, label, lines='-'):
            src = sorted([r for r in data if r['process']==proc and r['variant']==variant
                          and r['measure']=='shift' and float(r['cut'])<=150.], key=lambda r: float(r['cut']))
            t, y, se = np.array([[float(r[k]) for r in src] for k in ('cut',measure,measure+'_se')])
            ax.errorbar(t, 100*y, yerr=100*se, color=color, fmt=marker, ls=lines, ms=3.25,
                        capsize=1.65, elinewidth=.88, lw=1.15, mfc='white', label=label)
        ax.set_title(name, loc='left', fontsize=9.6, pad=3)
        ax.axhline(0.,color=NAVY,lw=.75)
        if i==3:
            series('initial','isr',RUST,'o','ISR')
            series('initial','fsr',RUST,'s','FSR', '--')
            series('uncapped_gap','isr',TEAL,'o','ISR')
            series('uncapped_gap','fsr',TEAL,'s','FSR', '--')
            ax.text(.05,.06,'Solid    ISR      Dashed    FSR', transform=ax.transAxes, color=NAVY,fontsize=7.55)
            ax.set_ylim(-8.85,2.5)
        else:
            series('initial','total',RUST,'o','Bounded MC')
            series('uncapped_gap','total',TEAL,'s','Positive MC')
            series('matched','total',BLUE,'^','Positive MC and scale controls',':')
        ax.set_xscale('log')
        ax.set_xticks([10,20,30,50,100,150],labels=['10','20','30','50','100','150'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y')
        ax.tick_params(labelsize=7.95,pad=1.8)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if i%2==0:
            ax.set_ylabel('MG − Pythia  [pp]')
        if i>1:
            ax.set_xlabel('Emission threshold  [GeV]')
        ax.set_xlim(9.25,161.)
    fig.legend(*rows[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,1.008),
               ncol=3,columnspacing=2.,handlelength=2.8,fontsize=8.6)
    save(fig,'competition')


def substitution():
    """One common shower rate and two independent integrations of M."""
    rows = get('response_nog')
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
    fig.subplots_adjust(left=.085, right=.987, wspace=.29, bottom=.218, top=.74)
    for i, (proc, title, ax) in enumerate(zip(PROC, NAMES, axes)):
        rec = selectrows(rows, process=proc)
        cut = arr(rec, 'cut')
        ax.set_title(title, fontsize=9.3, pad=5, loc='left')
        ax.set_xscale('log')
        ax.axhline(0., color=GRAY, lw=.9)
        ax.grid(axis='y')
        for name, label, color, shift, sym in (
                ('before', 'With G interpolation', RUST, .968, 's'),
                ('after', 'Pure MC counterterm', TEAL, 1.032, 'o')):
            y, e = arr(rec, name+'_pct'), arr(rec, name+'_se')
            ok = e > 0
            ax.errorbar(cut[ok]*shift, y[ok], yerr=e[ok], fmt=sym+'-', label=label,
                        ms=3.6, mew=.8, lw=1.2, color=color, capsize=1.7,
                        mfc='white' if name=='before' else color)
        ax.set_xticks([10, 20, 50, 100, 200], ['10','20','50','100','200'])
        ax.set_xlim(8.,240.)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(*[(-.32,.33),(-.68,.68),(-1.,3.1)][i])
        ax.set_xlabel('Recoil threshold  [GeV]', fontsize=8.3, labelpad=3)
        if i == 0:
            ax.set_ylabel(r'$(B K_{\rm PS}-M_B)/R$  [%]', fontsize=8.8, labelpad=1)
        ax.tick_params(labelsize=7.9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               fontsize=8.8, columnspacing=2.2, bbox_to_anchor=(.53, 1.01))
    save(fig, 'substitution')


def raw_page(name, plots, source='raw', sets=('match','cap','rawmc')):
    """Constant central data. Vary only the upper bound in the last two rows."""
    colors = BLUE, RUST, TEAL
    lines = '-', (0, (3, 1.65)), '-'
    items = ('Δ reference', 'Δr  ·  bounded MC term', 'Δr  ·  positive MC term')
    legend = [Line2D([], [], color=c, lw=1.6, ls=l, label=t, marker=m,
                     mfc='white' if m == 's' else c, markersize=3.65)
              for c, l, t, m in zip(colors, lines, items, ('', 's', 'o'))]
    fig, slots = frame(legend, height=5.89, gap=.445)
    for j, (proc, var, title, label, limits) in enumerate(plots):
        jets = var == 'nj'
        lo = 10. if var.startswith(('j1_', 'j2_')) else 0.
        vals = [spectrum(proc+'_'+s, var, lo, np.inf, prefix=source,
                         last=6 if jets else None) for s in sets]
        x, ref, err = vals[0]
        assert all(np.array_equal(q[0], x) for q in vals)
        def stat(s):
            r, = selectrows(get(source+'_tests'), tag=proc+'_'+s, var=var)
            return f"{float(r['chi2']):.1f}"
        test = f"χ²   {stat(sets[1])} → {stat(sets[2])}"
        a, b = axis_pair(fig, slots[j], title, j%2, label, x, logx=False, logy=not jets,
                         ratios=limits, tag=test, density=('pb / bin' if jets else 'pb / GeV'))
        if jets:
            b.set_xticks(np.arange(.5, 6), ['0', '1', '2', '3', '4', '≥5'])
            a.set_ylabel('pb / bin', fontsize=8.2, labelpad=2)
            a.set_ylim(0., 1.12*max(max(v[1]) for v in vals))
        else:
            if lo == 0:
                split = 3 if proc == 'dy' else 10
                b.set_xscale('symlog', linthresh=split, linscale=.56)
                for ax in (a, b):
                    ax.axvline(split, ls=':', color=GRAY, lw=.8)
                ticks = [0, 1, 3, 10, 30, 100, 200] if proc=='dy' else [0,5,10,30,100,300]
            else:
                b.set_xscale('log')
                ticks = [10,20,40,80,150,230]
            b.set_xticks(ticks, [str(z) for z in ticks])
            b.xaxis.set_minor_locator(NullLocator())
            a.set_xlim(x[0], x[-1])
        width = 1. if jets else np.diff(x)
        for idx in range(3):
            _, val, sigma = vals[idx]
            step(a, x, val/width, colors[idx], [2.,1.35,1.15][idx], lines[idx],
                 alpha=.94, logy=not jets)
            if idx:
                rate, se = ratio(val, sigma, ref, err)
                tr = b.xaxis.get_transform()
                xx = tr.transform(x)
                xx = tr.inverted().transform(xx[:-1]+[0., .34, .66][idx]*np.diff(xx))
                b.errorbar(xx, rate, yerr=se, color=colors[idx],
                           fmt='s' if idx==1 else 'o', ms=3, mew=.75, elinewidth=.95,
                           mfc='white' if idx==1 else TEAL)
    save(fig, name)


def bounded():
    raw_page('bound_top', [
        ('top', 'tt_pt', 'Top-pair recoil', r'$p_T(t\bar t)$  [GeV]', (.825,1.305,[.9,1.,1.2])),
        ('top', 'nj', 'Jet multiplicity', r'$N_{\rm jets}$,   $p_T>10$ GeV', (.86,1.245,[.9,1.,1.2])),
        ('top', 'j1_pt', 'Leading jet', r'$p_T(j_1)$  [GeV]', (.765,1.19,[.8,1.,1.1])),
        ('top', 'j2_pt', 'Second jet', r'$p_T(j_2)$  [GeV]', (.7,1.29,[.8,1.,1.2]))])
    raw_page('bound_singlet', [
        ('dy', 'll_pt', 'Drell–Yan', r'$p_T(\ell^+\ell^-)$  [GeV]', (.8,1.32,[.9,1.,1.2])),
        ('higgs', 'h_pt', 'Gluon fusion', r'$p_T(H)$  [GeV]', (.705,1.215,[.8,1.,1.1])),
        ('dy', 'j1_pt', 'Drell–Yan', r'$p_T(j_1)$  [GeV]', (.745,1.42,[.8,1.,1.3])),
        ('higgs', 'j1_pt', 'Gluon fusion', r'$p_T(j_1)$  [GeV]', (.82,1.185,[.9,1.,1.1]))])

def input_response():
    """Post-shower recoil spectra at fixed input hard events and paired seeds."""
    src = get('input_bins')
    tests = get('input_tests')
    choices = (('nominal', 'Nominal', BLUE, 'o', .30),
               ('pdf15', 'NLO PDF', RUST, 's', .50),
               ('nlo15', 'NLO PDF + two-loop coupling', TEAL, '^', .70))
    fig, axes = plt.subplots(3, 1, figsize=(7.18, 5.76))
    fig.subplots_adjust(top=.888, bottom=.082, left=.097, right=.977, hspace=.61)
    items = [Line2D([], [], marker=m, ms=3.2, color=c, label=title, lw=1.1,
                    mfc=c if m == 'o' else 'white') for _, title, c, m, _ in choices]
    fig.legend(handles=items, loc='upper center', bbox_to_anchor=(.52,1.007),
               frameon=False, ncol=3, fontsize=8.35, columnspacing=1.9)
    for ax, proc, var, label, scale, ticks, lim in zip(
        axes, PROC, ('ll_pt', 'h_pt', 'tt_pt'), NAMES, (3,10,10),
        ([0,1,3,10,30,100,230], [0,5,10,30,100,300], [0,5,10,30,100,300,550]),
        ((.785,1.34), (.73,1.205), (.87,1.34))):
        tag = proc+'_rawmc'
        ax.set_xscale('symlog', linthresh=scale, linscale=.56)
        ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0, ticks[-1])
        ax.set_ylim(*lim)
        ax.axhline(1., lw=.75, color=GRAY)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1,2,5,10]))
        ax.grid(axis='y', alpha=.21, lw=.54)
        ax.set_title(label, color=NAVY, loc='left', fontweight='bold', fontsize=9.7, pad=4.5)
        ax.set_ylabel('Δr / Δ', size=8.4, labelpad=3)
        ax.tick_params(axis='both', labelsize=7.75, length=2)
        out = []
        for variant, _, c, m, pos in choices:
            target = dict(tag=tag, var=var, test=variant)
            t, = selectrows(tests, **target)
            out.append(f"{float(t['chi2']):.1f}")
            values = [v for v in selectrows(src, **target) if v['high'] != 'inf']
            x = np.array([float(v['low']) for v in values]+[float(values[-1]['high'])])
            y, s = [np.array([float(v[k]) for v in values]) for k in ('ratio','ratio_se')]
            assert np.min(y-s)>lim[0] and np.max(y+s)<lim[1] and x[-1]==ticks[-1]
            step(ax, x, y, c, lw=1., alpha=.8)
            bars(ax, x, y, s, color=c, mark=m, offset=pos, logx=False)
        ax.set_title('χ²  (19 bins)      '+'   /   '.join(out), loc='right',
                     color=NAVY, fontsize=8.3, pad=4.5)
    axes[-1].set_xlabel('Transverse momentum of the produced system  [GeV]', fontsize=8.5, labelpad=2)
    save(fig, 'input_response')

def paired_process_axes(labels, *, height=3.12, top=.80, bottom=.18, left=.111, gap=.33):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, height))
    fig.subplots_adjust(top=top, left=left, bottom=bottom, right=.974, wspace=gap)
    for ax, label in zip(axes, labels):
        ax.set_title(label, loc='left', pad=6, fontsize=9.8)
        ax.grid(axis='y')
    for n, c, m in zip(NAMES[:3], (TEAL, RUST, BLUE), ('o', 's', '^')):
        axes[0].plot([], [], color=c, marker=m, ms=3.7, label=n, lw=1.25)
    fig.legend(loc='upper center', ncol=3, columnspacing=2)
    return fig, axes


def phys_strip():
    src = get("strip")
    fig, axes = paired_process_axes(("Missing integrated rate", "Change in no-emission probability"),
                                    height=3.18, left=.098, gap=.31)
    for ax, key, factor, limits in zip(axes, ('loss', 'shift'), (1., -1.),
                                       ((1.e-11, .05), (1.e-11, 2.e-5))):
        for p, c, m in zip(PROC[:3], (TEAL, RUST, BLUE), ('o', 's', '^')):
            rows = [r for r in src if r['process'] == p and r['variant'] == 'damped'
                    and r['kernel'] == 'positive' and float(r['cut']) <= 4]
            x = [float(r['cut']) for r in rows]
            y = np.array([factor*float(r[key]) for r in rows])
            s = np.array([float(r[key+'_se']) for r in rows])
            assert len(x) == 6 and np.all(y > 0)
            ax.errorbar(x, y, yerr=s, marker=m, ms=3.6, lw=1.3, color=c,
                        capsize=2, elinewidth=.8)
        ax.set(yscale='log', xlim=(.88, 4.12), ylim=limits, xticks=[1, 1.5, 2, 2.5, 3, 4],
               xlabel='Threshold  t  [GeV]')
        ax.set_ylabel('Lost exponent' if key == 'loss' else 'Fixed − adaptive')
        ax.yaxis.set_minor_locator(NullLocator())
    save(fig, "strip")


def projection_test():
    data = get('projection')
    fig, axes = paired_process_axes(('Projected ISR and massive FSR', 'Technical floor alone'),
                                    left=.102, gap=.31)
    for ax, key in zip(axes, ('loss_pct', 'floor_pct')):
        for p, c, m in zip(PROC[:3], (TEAL, RUST, BLUE), ('o', 's', '^')):
            a = [v for v in data if v['process'] == p and v['cumulative'] == '1']
            x = [int(v['low']) for v in a]
            y, err = [np.array([float(v[col]) for v in a]) for col in (key,key+'_se')]
            assert x == [2, 5, 10, 20, 30, 50, 100]
            if key == 'loss_pct':
                ax.errorbar(x, y, yerr=err, ms=3.6, marker=m, lw=1.2, color=c, capsize=2)
            else:
                ax.errorbar(x, y, yerr=err, ms=3.8, marker=m, lw=1.15, color=c, capsize=2,
                            markerfacecolor='white' if p != 'dy' else c, zorder=1+PROC.index(p))
        ax.set_xscale('log')
        ax.set_xticks(x, list(map(str, x)))
        ax.set(xlim=(1.7, 119), xlabel='Recoil cut  [GeV]', ylabel='Fraction of real rate  [%]')
        ax.xaxis.set_minor_locator(NullLocator())
        if key == 'loss_pct':
            ax.set(yscale='log', ylim=(.00003, 28.))
        else:
            ax.set_yscale('symlog', linthresh=.00001)
            ax.set_yticks([0.,1.e-5,1.e-3,.1,1.], ['0', '10⁻⁵', '10⁻³', '0.1', '1'])
            ax.set_ylim(-3.e-6, 4.5)
    save(fig, 'projection')


def bound_derivative():
    src = get('derivative')
    fig, axes = paired_process_axes(('Coefficient above 30 GeV', 'After removing the linear residual'),
                                    height=3.1, left=.095, gap=.35)
    for proc, c, mark in zip(PROC[:3], (TEAL, RUST, BLUE), ('o', 's', '^')):
        table = get('support') if proc == 'dy' else src
        row, = [r for r in table if r['process'] == proc and r['cumulative'] == '1' and r['low'] == '30']
        den = np.array([2**n for n in range(8,-1,-1)])
        for ix, (ax, prefix) in enumerate(zip(axes, ('D','rich'))):
            d = den if not ix else den[1:6]
            v = np.array([float(row[prefix+str(j)]) for j in d])/float(row['analytic'])
            err = np.array([float(row[prefix+str(j)+'_se']) for j in d])/float(row['analytic'])
            if ix:
                assert np.all(v < 0)
                ax.errorbar(1./d, -v, yerr=err, ms=3.5, lw=1.15, marker=mark, color=c, capsize=1.7)
            else:
                # D and the analytic prediction are measured on the very same points.
                ax.plot(1./d, v, ms=3.5, lw=1.15, marker=mark, color=c)
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Coupling multiplier  λ')
    axes[0].axhline(1., color=NAVY, lw=.8, ls='--', zorder=-1)
    axes[0].set_xticks([1./256,1./64,1./16,1./4,1.], ['1/256','1/64','1/16','1/4','1'])
    axes[0].set(ylim=(.18,1.059), ylabel='D(λ) / D(0)')
    axes[1].set(yscale='log', ylabel='|2 D(λ/2) − D(λ) − D(0)| / D(0)')
    axes[1].set_xticks(1./den[1:6], [f'1/{x}' for x in den[1:6]])
    axes[1].plot(1./den[1:5], .48/den[1:5]**2, lw=.9, color=NAVY, ls='--')
    axes[1].text(.010,.000105,'λ²', ha='center', size=8.6)
    save(fig, 'bound_derivative')

def density_limit():
    """Upper limit on the density dependence of survival, fixed Born samples."""
    src = [r for r in get("density") if r["kernel"] == "2"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.62))
    fig.subplots_adjust(left=.098, right=.975, bottom=.19, top=.79, wspace=.33)
    for ax, sample, title, ceiling, digits in zip(
            axes, ("all", "bottom"), ("All Drell–Yan", "Bottom-initiated Drell–Yan"),
            (.047, 2.06), (3, 1)):
        rows = [r for r in src if r["process"] == "dy" and r["sample"] == sample
                and float(r["cut"]) <= 15.]
        t, val, err = np.array([[float(r[k]) for r in rows]
                                for k in ("cut", "limit1", "limit1_se")])
        ax.set_title(title, loc="left", size=9.6, pad=6)
        ax.grid(axis="y")
        ax.set(xlim=(-.2, 15.15), ylim=(0, ceiling), xticks=(0, 2, 5, 8, 10, 12, 15))
        ax.set_xlabel("Minimum scale  [GeV]", size=8.55)
        ax.set_ylabel("Upper bound  [pp]", size=8.55)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda x, _, d=digits: f"{x:.{d}f}" if x else "0"))
        ax.tick_params(labelsize=7.9)
        ax.axvspan(-.2, 6.788225099390856, color="#eef4f7", lw=0)
        ax.axvline(6.788225099390856, color=GRAY, ls=(0,(3,3)), lw=.9)
        ax.fill_between(t, 100*np.maximum(0, val-err), 100*(val+err), lw=0,
                        color=TEAL, alpha=.17)
        ax.plot(t, 100*val, marker="o", markersize=2.45, color=TEAL, lw=1.25)
        ax.text(.97, .94, f"{int(rows[0]['n']):,} states", ha="right", va="top",
                transform=ax.transAxes, color=NAVY, size=8.05)
    save(fig, "density_limit")


def transport_control():
    """Effect of changing the first-emission inputs on paired no-branching rates."""
    src = get("transport")
    labels = (("unbound", "Hard inputs", BLUE, "o"),
              ("one_loop", "Shower coupling", RUST, "s"),
              ("transport13", "Also shower PDF evolution", TEAL, "^"),
              ("born13", "Full ratio and Born scales", PURPLE, "D"))
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.95))
    fig.subplots_adjust(left=.097, right=.975, top=.863, bottom=.094, hspace=.52)
    handles = [Line2D([], [], lw=1.2, marker=m, ms=3., color=c, label=title,
                      ls="--" if j == 3 else "-") for j, (_,title,c,m) in enumerate(labels)]
    fig.legend(handles=handles, ncol=2, loc="upper center", columnspacing=4.6,
               bbox_to_anchor=(.50,1.014), fontsize=8.5)
    for ax, proc, title in zip(axes, PROC, NAMES):
        ax.set_xscale("log")
        ticks = [.5, 1, 2, 5, 10, 20, 50, 100]
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        ax.set_xlim(.47, 106)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("MG − PS  [pp]", size=8.2, labelpad=3)
        ax.tick_params(axis="both", labelsize=7.65, pad=2)
        ax.grid(axis="y")
        ax.axhline(0, lw=.9, color=GRAY)
        ax.set_title(title, loc="left", size=9.4, pad=3.3)
        for j, (law, _, color, mark) in enumerate(labels):
            rows = [r for r in src if r["process"] == proc and r["sample"] == "all"
                    and r["test"] == law+"_py13" and .5 <= float(r["t"]) <= 100.]
            x, y, er = np.array([[float(r[k]) for r in rows] for k in ("t", "sv", "sv_se")])
            ax.plot(x, 100*y, lw=1.15, color=color, ls=(0,(3,2)) if j == 3 else "-",
                    zorder=3 if j != 2 else 6)
            selected = np.isin(x, ticks)
            ax.errorbar(x[selected]*(1. + .026*(j-1.5)), 100*y[selected], 100*er[selected],
                        marker=mark, ls="none", ms=2.55, color=color, lw=.85, capsize=1.55)
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    axes[-1].set_xlabel("Minimum scale  [GeV]", size=8.5, labelpad=4)
    save(fig, "transport_control")

def top_gluon_threshold():
    """Two distinct scales. First-winning probabilities and integrated real loss."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.88))
    fig.subplots_adjust(left=.083, right=.985, bottom=.18, top=.80, wspace=.31)
    left, right = axes
    for ax, title in zip(axes, ("Which history wins?", "Real term sent to the Born")):
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(title, fontsize=9.5, loc="left", pad=21.)
        ax.tick_params(axis="both", labelsize=7.9, pad=2)
        ax.grid(axis="y", zorder=0)
    sample = [r for r in get("transport_mass") if r["test"] == "mass_transport13"
              and r["sample"] == "all" and 1 <= float(r["t"]) <= 20]
    for label, key, mark, color in (("ISR", "isr", "s", RUST), ("FSR", "fsr", "^", BLUE),
                                     ("Empty", "sv", "o", TEAL)):
        x, y, err = np.array([[float(d[k]) for d in sample] for k in ("t",key,key+"_se")])
        left.errorbar(x, y*100, err*100, marker=mark, ms=3, lw=1.2, capsize=1.4,
                      color=color, label=label)
    left.axhline(0, color=GRAY, linewidth=.8, zorder=0)
    left.set_xticks([1, 2, 3, 5, 10, 15, 20], ["1", "2", "3", "5", "10", "15", "20"])
    left.set_xlabel("Evolution threshold  [GeV]", fontsize=8.4)
    left.set_ylabel("Effect of the veto  [pp]", fontsize=8.4, labelpad=2.7)
    for run, color, mark in (("1", BLUE, "o"), ("2", RUST, "^")):
        rows = [r for r in get("repeat_mass") if r["run"] == run and int(r["cumulative"])
                and float(r["low"]) <= 50]
        x, y, err = np.array([[float(d[k]) for d in rows] for k in ("low","mass_pct","mass_pct_se")])
        right.errorbar(x*(.969 if run == "1" else 1.031), y, err, color=color, marker=mark,
                       ls="--" if run == "1" else "-", lw=1.1, ms=3.2, capsize=1.8,
                       label=f"{int(rows[0]['n']):,} points")
    right.set_yscale("log")
    right.set_yticks([1e-6,1e-4,1e-2,1])
    right.set_xticks([2, 5, 10, 20, 30, 50], ["2","5","10","20","30","50"])
    right.set_xlabel(r"Minimum $p_{\rm T}(t\bar t)$  [GeV]", fontsize=8.4)
    right.set_ylabel("Share of the real term  [%]", fontsize=8.4, labelpad=2)
    for ax in axes:
        ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, fontsize=7.4,
                  handlelength=1.35, columnspacing=1.3, borderpad=.15, handletextpad=.51)
    save(fig, "top_gluon_threshold")

def restore_recoil():
    """Four ways of handling the unassigned real term under smooth ISR."""
    inputs = get("restore_bins")
    plots = (("dy", "ll_pt", 20., (.44, 1.70, [.5, 1., 1.5])),
             ("higgs", "h_pt", 30., (.64, 1.12, [.7, .85, 1.])),
             ("top", "tt_pt", 60., (.78, 1.22, [.85, 1., 1.15])))
    choices = (("rawmc", "Projection", GRAY, "v"),
               ("retain", "Global", RUST, "s"),
               ("keepord", "Ordered", PURPLE, "^"),
               ("restore", "Restored", TEAL, "o"))
    fig = plt.figure(figsize=(7.22, 3.28))
    grid = fig.add_gridspec(1, 3, left=.084, right=.986, top=.791, bottom=.148, wspace=.31)
    legend = [Line2D([], [], color=BLUE, lw=2., label="Δ")]
    for j, (p, v, end, limits) in enumerate(plots):
        for i, (suffix, label, color, sym) in enumerate(choices):
            tag = p + "_" + suffix
            rows = [r for r in inputs if r["tag"] == tag and r["var"] == v
                    and float(r["high"]) <= end]
            x = np.r_[0., [float(r["high"]) for r in rows]]
            ref, y, ratio_, err = np.array([[float(r[k]) for r in rows]
                                           for k in ("ref", "cand", "ratio", "ratio_se")])
            if not i:
                ax, bot = axis_pair(fig, grid[j], NAMES[j], j, r"Recoil $p_T$  [GeV]",
                                    x, logx=False, logy=False, ratios=limits,
                                    density="pb / GeV", ticks=np.linspace(0., end, 5 if j == 0 else 4))
                step(ax, x, ref/np.diff(x), BLUE, lw=2.3)
            if not j:
                legend.append(Line2D([], [], color=color, marker=sym, ms=3., label=label, lw=1.2))
            step(ax, x, y/np.diff(x), color, lw=1.25 if i == 3 else .97, ls="--" if i == 0 else "-")
            bars(bot, x, ratio_, err, color, sym, offset=.22+.18*i, logx=False)
            if np.any((ratio_ < limits[0]) | (ratio_ > limits[1])):
                raise ValueError(f"central value cropped in {tag}")
        ax.set_ylim(bottom=0., top=ax.get_ylim()[1]*1.04)
    fig.legend(handles=legend, ncol=5, loc="upper center", columnspacing=1.55,
               bbox_to_anchor=(.51,1.006), fontsize=8.55, handlelength=2.)
    save(fig, "restore_recoil")


def repeat_spectra():
    """Independent repeats of two representative prescriptions."""
    inputs = get("repeat_bins")
    choices = (("first", "First pair", RUST, "s"), ("second", "Independent repeat", TEAL, "o"))
    legend = [Line2D([], [], color=c, label=t, marker=m, ms=3.3, lw=0)
              for _,t,c,m in choices]
    fig, panels = plt.subplots(2, 2, figsize=(7.18, 4.27))
    fig.subplots_adjust(left=.082, right=.98, top=.812, bottom=.112, wspace=.235, hspace=.56)
    plots = (("higgs", "h_pt", "Higgs recoil", 220.), ("top", "tt_pt", "Top-pair recoil", 400.),
             ("higgs", "j2_pt", "Higgs · second jet", 130.), ("top", "j2_pt", "Top pair · second jet", 170.))
    for j, (ax, (proc, var, name, extent)) in enumerate(zip(panels.flat, plots)):
        cut = 10. if j > 1 else 0.
        ax.set_title(name, loc="left", size=9.25, pad=4)
        ax.axhline(1., lw=1., color=BLUE)
        ax.grid(axis="y")
        ax.set_xlabel(r"$p_T$  [GeV]", size=8.5, labelpad=1)
        if j % 2 == 0:
            ax.set_ylabel("Ratio to Δ", size=8.5, labelpad=2)
        ax.set_xscale("log" if cut else "symlog", **({} if cut else dict(linthresh=10., linscale=.48)))
        ticks = ([0, 5, 10, 20, 50, 100, 200] if not cut else [10, 15, 20, 30, 50, 80, 120])
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(cut, extent)
        ax.tick_params(labelsize=7.9, pad=2)
        for i, (which, title, color, sym) in enumerate(choices):
            rows = [r for r in inputs if r["process"] == proc and r["var"] == var
                    and r["test"] == which and cut <= float(r["low"]) < extent]
            x = np.r_[cut, [float(r["high"]) for r in rows]]
            assert x[-1] == extent
            yy, ee = np.array([[float(r[k]) for r in rows] for k in ("ratio", "ratio_se")])
            bars(ax, x, yy, ee, color, sym, .35+.3*i, logx=bool(cut))
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=(1, 2, 2.5, 5, 10)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    fig.legend(handles=legend, ncol=2, loc="upper center", columnspacing=3.,
               bbox_to_anchor=(.5, 1.01), fontsize=8.7, handlelength=1.3)
    save(fig, "repeat_spectra")

def input_shifts():
    """One pair of hard samples per panel, with a shared Delta denominator."""
    rows = get("transport_bins")
    panels = (("dy", "ll_pt", "Drell–Yan", 2),
              ("higgs", "h_pt", "Higgs", 5), ("top", "tt_pt", "Top pair", 5))
    variants = [("restore", "Hard coupling and PDFs", RUST, "s"),
                ("psrestore", "Shower coupling and PDF evolution", TEAL, "o")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.37))
    fig.subplots_adjust(left=.078, right=.978, top=.82, bottom=.113, wspace=.295, hspace=.56)
    for k, ax in enumerate(axes.flat):
        i = k % 3
        proc, var, name, cut = panels[i]
        upper = k < 3
        if upper:
            extent = (100., 130., 200.)[i]
            ax.set_title(name + "  ·  recoil", loc="left", fontsize=9.2, pad=4)
            ax.set_xscale("symlog", linthresh=10, linscale=.54)
            ticks = [0, 5, 10, 20, 50, 100] + ([200] if i == 2 else [])
            xlabel = r"$p_T$   [GeV]"
        else:
            var = "absy"
            extent = 4. if i < 2 else 2.5
            ticks = [0, 1, 2, 3, 4] if i < 2 else [0, 1, 2]
            ax.set_title(name + rf"  ·  $p_T<{cut}$ GeV", loc="left", fontsize=9.2, pad=4)
            xlabel = r"$|y|$"
        ax.axhline(1., lw=1., color=BLUE)
        ax.grid(axis="y")
        if i == 0:
            ax.set_ylabel("Ratio to Δ", size=8.5, labelpad=2)
        ax.set_xlabel(xlabel, size=8.6, labelpad=1)
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.set_xlim(0, extent)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7.8, pad=2)
        ref = None
        for j, (suffix, label, col, mark) in enumerate(variants):
            r = [row for row in rows if row["tag"] == proc + "_" + suffix and
                 row["var"] == var and float(row["low"]) < extent]
            x = np.r_[[float(a["low"]) for a in r], extent]
            assert x[0] == 0. and np.all(np.diff(x) > 0)
            assert all(min(float(a["high"]), extent) == b for a, b in zip(r, x[1:]))
            r0 = [a["ref"] for a in r]
            if ref is not None:
                assert r0 == ref
            ref = r0
            y, e = np.array([[float(a[t]) for a in r] for t in ("ratio", "ratio_se")])
            bars(ax, x, y, e, col, mark, .34+.32*j, logx=False)
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=(1, 2, 2.5, 5, 10)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    handles = [Line2D([], [], color=c, label=s, marker=m, ms=3.4, lw=0)
               for _,s,c,m in variants]
    fig.legend(handles=handles, loc="upper center", ncol=2, columnspacing=2,
               bbox_to_anchor=(.5, 1.01), fontsize=8.9, handlelength=1.25)
    save(fig, "input_shifts")

def rapid_sudakov():
    """Same Born draws, two different conditionings. The gaps are paired."""
    rows = [r for r in get("rapidity_survival")
            if r["process"] == "dy" and r["subset"] == "all"]
    opt = (("transport13", "py13", "Evolution only, set 13", RUST, "o"),
           ("direct13", "py13", "Full ratio, set 13", BLUE, "s"),
           ("transport15", "py15", "Evolution only, set 15", TEAL, "^"))
    fig, axes = plt.subplots(1, 2, figsize=(7.18, 2.94))
    fig.subplots_adjust(top=.76, bottom=.169, left=.081, right=.976, wspace=.26)
    for j, ax in enumerate(axes):
        ax.axhline(0, lw=.86, color=GRAY, zorder=1)
        ax.grid(axis='y')
        ax.set_title([r"At $t=2$ GeV", r"Forward pairs, $|y_B|\geq 3.5$"][j],
                     fontsize=9.5, loc="left", pad=5)
        for n, (key, base, _, color, marker) in enumerate(opt):
            selected = [r for r in rows if r["reference"] == base and r["choice"] == key and
                        (float(r["low"]) == 3.5 and float(r["t"]) <= 50
                         if j else float(r["t"]) == 2)]
            x, y, err = np.array([[float(r[k]) for r in selected]
                                  for k in ("t" if j else "low", "gap", "gap_se")])
            if j:
                assert x[0] == 0 and x[-1] == 50 and np.all(np.diff(x) > 0)
                ax.plot(x, y*100, lw=1.38, color=color)
                ax.fill_between(x, (y-err)*100, (y+err)*100, color=color, alpha=.16, lw=0)
            else:
                assert np.array_equal(x, np.arange(8)*.5)
                bars(ax, np.r_[x,4], 100*y, 100*err, color, marker, .23+.27*n, logx=False)
        ax.tick_params(labelsize=8, pad=2)
        if j:
            ax.set_xscale("symlog", linthresh=1, linscale=.58)
            ticks = [0, 1, 2, 5, 10, 20, 50]
            ax.set_xlim(0, 50)
            ax.axvspan(0, 1, color=GRAY, alpha=.08, lw=0)
            ax.set_xlabel(r"Minimum scale $t$   [GeV]", size=8.6, labelpad=1)
        else:
            ax.set_ylabel("MG − Pythia   [percentage points]", size=8.4, labelpad=2)
            ax.set_xlim(0, 4)
            ax.set_xlabel(r"Born rapidity $|y_B|$", size=8.6, labelpad=1)
            ticks = [0, 1, 2, 3, 4]
        ax.set_ylim(-1.6, 7)
        ax.set_yticks([-1, 0, 1, 2, 3, 4, 5, 6])
        ax.set_xticks(ticks, labels=list(map(str, ticks)))
        ax.xaxis.set_minor_locator(NullLocator())
    items = [Line2D([], [], marker=m, color=c, label=label, ms=3.3, lw=1.1)
             for _,_,label,c,m in opt]
    fig.legend(handles=items, loc="upper center", ncol=3, columnspacing=1.28,
               bbox_to_anchor=(.5, 1.01), fontsize=8.6, handlelength=1.12)
    save(fig, "rapid_sudakov")
if __name__ == '__main__':
    recoil()
    rapidity()
    hard()
    classes()
    jetcut()
    jets(1)
    jets(2)
    excess()
    paired()
    restart()
    power_test()
    repeat_test()
    difference_test()
    convention_test()
    ir_inputs()
    beta_test()
    conversion_test()
    angular_test()
    open_window()
    competition()
    substitution()
    bounded()
    input_response()
    dy_classes()
    phys_strip()
    projection_test()
    bound_derivative()
    density_limit()
    transport_control()
    top_gluon_threshold()
    restore_recoil()
    repeat_spectra()
    input_shifts()
    rapid_sudakov()
