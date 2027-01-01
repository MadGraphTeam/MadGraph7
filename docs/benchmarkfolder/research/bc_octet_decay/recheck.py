"""Second check (by the agent that tried to refute the result).

  recheck.py loops   the P -> S term from the loop results alone, without
                     ONIA_IR_POLES: c1(30/90) - c1(60/60) of data/reverse_*.json
                     against the T link of data/poles_*.json
  recheck.py wuu     Bc+(1|1P18) > w+ u u~ at mass ratios and points that
                     run_checks.py does not use, with the controls;
                     data/recheck_1p18_wuu_dec.json
"""
import json, math, os, sys
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
load = lambda n: json.load(open(os.path.join(DATA, n)))


def loops():
    # massive octet + gluon, mu = M, 3 light flavours: -(C_A+gamma_g) - 2 C_A ln(M^2/(M^2-m_W^2))
    m, mw = load('poles_1p18_wg_dec.json')['masses'][:2]
    print('analytic pole at equal masses %.13f' % (-7.5 - 6 * math.log(m * m / (m * m - mw * mw))))
    for s in ('1p18', '3p08', '3p18', '3p28'):
        c = dict((r['m_c'], r['decay']['single_norm']) for r in load('reverse_%s_wg.json' % s)['rows']
                 if r['mode'] == 'QP' and r['tag'] == 'rest')
        t = load('poles_%s_wg_dec.json' % s)['controls']['as template'][0]['links'][0]['contr']
        print('%s > w+ g: computed c1 at 60/60 %.13f | c1(30/90)-c1(60/60) %.13f | T link %.13f' % (s, c[60.], c[30.] - c[60.], t))


def wuu():
    from common import olc
    import controls
    d, p = controls.copy('1p18_wuu_dec')
    out = []
    for mode in (-1, 4):
        olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
        for mc, mb in ((90., 30.), (50., 70.), (70., 50.), (10., 110.), (110., 10.)):
            olc.set_masses(d, {4: mc, 5: mb})
            m = olc.driver_masses(p)
            pts = olc.decay_points(m[1:], m[0], count=2, seed=11)
            for v in ('', 'R', 'K', 'RK') if mode == -1 else ('',):
                for i, r in enumerate(controls.evaluate(p, pts, m[0], v)):
                    s = dict((k, sum(x['contr'] for x in r['links'] if x['kind'] == k)) for k in 'DT')
                    out.append(dict(mode='QP' if mode == 4 else 'default', m_c=mc, m_b=mb, point=i, momenta=pts[i], variant=v, D=s['D'], T=s['T'],
                                    **dict((k, r[k]) for k in ('born', 'finite_norm', 'single_norm', 'predicted_single_norm', 'double_norm', 'ret_code'))))
                    print('%-7s %g/%g point %d %-2s c1 %.12f pred - c1 %+.2e T %+.6f D %+.6f code %d' % (out[-1]['mode'], mc, mb, i, v or '-',
                          r['single_norm'], r['predicted_single_norm'] - r['single_norm'], s['T'], s['D'], r['ret_code']), flush=True)
    json.dump(out, open(os.path.join(DATA, 'recheck_1p18_wuu_dec.json'), 'w'), indent=1)


dict(loops=loops, wuu=wuu)[sys.argv[1]]()
