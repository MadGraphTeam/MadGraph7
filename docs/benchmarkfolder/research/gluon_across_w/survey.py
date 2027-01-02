"""Task 1: which [virt=QCD] processes with a bound state lose loops with an
electroweak boson to MadLoop's filter. Diagram generation only (no output).

  survey.py GROUP [INDEX ...]     GROUP: stock, vcb, bench (the
                                processes of docs/benchmarkfolder) induced or lepton; data/survey_GROUP.json

Per process: the Born diagrams, the loops before and after the filter, the
dropped loops by type ('cross': a gluon next to the boson, two quark lines
connected; 'line': the boson alone on one quark line), and MadGraph's
warnings."""
import json, logging, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, HERE]
import gxfilter
import madgraph.interface.master_interface as mi
W = os.environ['GXW']
NT = ' / t t~'
STOCK = [
    # one electroweak boson between two quark lines
    'u u~ > Jpsi(1|3S11) QED=2 QCD=0', 'u u~ > Jpsi(1|3S11) g QED=2 QCD=1', 'u u~ > Jpsi(1|3S11) g',
    'd d~ > Jpsi(1|3S11) g QED=2 QCD=1', 'u g > Jpsi(1|3S11) u QED=2 QCD=1',
    'Jpsi(1|3S11) > u u~ QED=2 QCD=0', 'Jpsi(1|3S11) > u u~ g QED=2 QCD=1', 'Upsilon(1|3S11) > c c~ QED=2 QCD=0',
    'u u~ > Jpsi(1|3S18) g QED=2 QCD=1', 'u u~ > etac(1|1S01) g QED=2 QCD=1', 'u u~ > etac(1|1S08) g QED=2 QCD=1',
    'u u~ > Jpsi(1|3S18) QED=2 QCD=0', 'u u~ > Jpsi(1|3S18)', 'u u~ > chic1(1|3P11) g QED=2 QCD=1',
    'u u~ > chic1(1|3P11) QED=2 QCD=0',
    'Jpsi(1|3S18) > u u~', 'Jpsi(1|3S18) > u u~ QED=2 QCD=2',
    # photon fragmentation next to QCD
    'g g > Jpsi(1|3S11) g', 'g g > Jpsi(1|3S11) Jpsi(1|3S11) QED=2 QCD=2', 'g g > Jpsi(1|3S11) Jpsi(1|3S11)',
    'g g > Jpsi(1|3S11) c c~', 'g g > Jpsi(1|3S11) c c~ QED=2 QCD=2',
    'e+ e- > Jpsi(1|3S11) c c~', 'e+ e- > Jpsi(1|3S11) c c~ QED=4 QCD=0', 'e+ e- > Jpsi(1|3S11) etac(1|1S01)',
    'e+ e- > Jpsi(1|3S11) etac(1|1S01) QED=4 QCD=0', 'e+ e- > Jpsi(1|3S11) g g',
    'z > Jpsi(1|3S11) c c~', 'z > Jpsi(1|3S11) c c~ QED=3 QCD=0', 'h > Jpsi(1|3S11) c c~', 'h > Jpsi(1|3S11) a',
    # Higgs boson
    'b b~ > chic0(1|3P01) QED=2 QCD=0', 'b b~ > chic0(1|3P01) g QED=2 QCD=1', 'chib0(1|3P01) > c c~ g QED=2 QCD=1',
    # W with the diagonal CKM matrix
    'u d~ > Jpsi(1|3S11) c s~', 'u s > Jpsi(1|3S11) d c', 'u s > Bc+(1|1S01) d b', 'u d~ > Bc+(1|1S01) b s~',
    'u d~ > Jpsi(1|3S18) w+', 'u d~ > Jpsi(1|3S11) w+ g', 'w+ > Jpsi(1|3S11) c s~', 'w+ > Bc+(1|1S01) b s~',
    'e+ ve > Jpsi(1|3S11) c s~', 'e+ ve > chic0(1|3P01) c s~',
    # QCD only
    'g g > Bc+(1|1S01) b c~', 'u u~ > Bc+(1|1S01) b c~', 'g g > Bc+(1|1S01) Bc-(1|1S01)',
    'u u~ > Bc+(1|1S01) Bc-(1|1S01)', 'u u~ > Bc+(1|1S01) Bc-(1|1S01) QED=2 QCD=2', 'e+ e- > Bc+(1|1S01) Bc-(1|1S01)',
    'a a > Bc+(1|1S01) Bc-(1|1S01)',
]
VCB = ['u d~ > %s%s' % (s, x) for x in (' g', '') for s in (
    'Bc+(1|1S01)', 'B*c+(1|3S11)', 'Bc+(1|1S08)', 'B*c+(1|3S18)', 'Bc1L+(1|1P11)', 'B*c0+(1|3P01)', 'Bc1H+(1|3P11)',
    'B*c2+(1|3P21)', 'Bc+(1|1P18)', 'B*c+(1|3P08)', 'B*c+(1|3P18)', 'B*c+(1|3P28)')] + [
    '%s > u d~%s' % (s, x) for x in (' g', '') for s in (
        'Bc+(1|1S01)', 'B*c+(1|3S11)', 'Bc+(1|1S08)', 'B*c+(1|3S18)', 'Bc1H+(1|3P11)', 'B*c+(1|3P18)')] + [
    'u g > B*c+(1|3S11) d', 'u g > B*c+(1|3S18) d', 'c s~ > B*c+(1|3S11) g', 'B*c+(1|3S11) > c s~ g',
    'u d~ > B*c+(1|3S11) g g', 'u d~ > B*c+(1|3S11) a', 'u d~ > B*c+(1|3S18) a',
    'e+ ve > B*c+(1|3S11) g', 'B*c+(1|3S18) > e+ ve g', 'B*c+(1|3S18) > w+ g', 'w+ g > B*c+(1|3S18)',
    'Bc+(1|1P18) > w+ u u~', 'B*c+(1|3S11) > w+ g g', 'Bc+(1|1S01) > Jpsi(1|3S11) e+ ve',
    'Bc+(1|1S01) > etac(1|1S01) u d~', 'g g > Bc+(1|1S01) w-',
]

# the [virt=QCD] processes of docs/benchmarkfolder, docs/onia_loop.md and tools/onia_loop_validate.py, as written there
BENCH = [x + ' [virt=QCD]' for x in (
    'a a > etac(1|1S01)', 'e+ e- > Jpsi(1|3S11)', 'g g > etac(1|1S01)', 'g g > etac(1|1S08)', 'u u~ > Jpsi(1|3S18)',
    'e+ e- > etac(1|1S01) a / z t t~ b b~', 'e+ e- > Jpsi(1|3S11) etac(1|1S01) / z t t~ b b~ QED=2',
    'g g > Jpsi(1|3S11) g', 'g g > etac(1|1S08) g', 'g g > Jpsi(1|3S18) g', 'a a > chic0(1|3P01)', 'a a > chic2(1|3P21)',
    'g g > chic0(1|3P01)', 'g g > chic2(1|3P21)', 'g g > Jpsi(1|3P08)', 'g g > Jpsi(1|3P28)', 'a g > Jpsi(1|3P08)',
    'a g > Jpsi(1|3P28)', 'g g > etac(1|1P18)',
    'u u~ > chic0(1|3P01) g', 'u u~ > chib0(1|3P01) g', 'g g > chic0(1|3P01) g', 'g g > chib0(1|3P01) g',
    'e+ e- > Jpsi(1|3P08) g', 'e+ e- > Jpsi(1|3P18) g', 'e+ e- > etac(1|1P18) g', 'e+ e- > Upsilon(1|3P28) g',
    'e+ e- > etab(1|1P18) g', 'g g > etac(1|1S01) g', 'g g > etab(1|1S08) g', 'g g > Upsilon(1|3S11) g',
    'u u~ > etac(1|1S01) g', 'u u~ > etac(1|1S01) g / t t~ b b~', 'g u > etac(1|1S01) u', 'g u > chic0(1|3P01) u',
    'u u~ > Jpsi(1|3S18) g / t t~ b b~', 'u g > Jpsi(1|3S18) u / t t~ b b~', 'u u~ > etab(1|1S01) g / t t~',
    'g g > Bc+(1|1S01) Bc-(1|1S01) / t t~ QED=0', 'g g > Bc+(1|1S01) Bc-(1|1S01)',
    'c b~ > Bc+(1|1S01) etac(1|1S01) / t t~ QED=0', 'g g > Jpsi(1|3S11) Jpsi(1|3S11) / t t~ QED=0',
    'u u~ > Jpsi(1|3S11) Jpsi(1|3S11) / t t~ QED=0', 'a a > Bc+(1|1S01) B*c-(1|3S11) / t t~ QED=2 QCD=2',
    'e+ e- > Bc+(1|1S01) Bc-(1|1S01) / z t t~ QED=2', 'e+ e- > Bc+(1|1S01) b c~ / z t t~ QED=2',
    'e+ e- > Bc1L+(1|1P11) b c~ / z t t~ QED=2', 'e+ e- > chic0(1|3P01) hc(1|1P11)',
    'e+ e- > Jpsi(1|3S11) chic2(1|3P21) / z QED=2', 'e+ e- > Jpsi(1|3S11) chic1(1|3P11) / z t t~ b b~ QED=2',
    'e+ e- > chic0(1|3P01) c c~ / t t~ b b~ QED=2', 'e+ ve > Jpsi(1|3S11) c s~ / t t~ b b~ QED=2',
    'e+ ve > chic0(1|3P01) c s~ / t t~ b b~ QED=2', 'g g > chic0(1|3P01) chic0(1|3P01)',
    'u u~ > chic0(1|3P01) Jpsi(1|3P08)', 'g g > chic1(1|3P11) chib0(1|3P01)',
    'etac(1|1S01) > a a', 'etac(1|1S01) > g g', 'etac(1|1S08) > g g', 'chic0(1|3P01) > a a', 'chic1(1|3P11) > u u~ g',
    'Jpsi(1|3S18) > u u~', 'Jpsi(1|3S11) > e+ e- / z', 'Upsilon(1|3P08) > chic0(1|3P01) a g / t t~',
    'Upsilon(1|3P08) > Jpsi(1|3P08) a a / t t~', 'e+ e- > chic1(1|3P11)',
    'etac(1|1S01) g > g g', 'Jpsi(1|3S18) g > u u~', 'e- ve~ > chic0(1|3P01) c~ s / t t~ b b~ QED=2',
    'e+ e- > Jpsi(1|3S11) etac(1|1S01) / z QED=2', 'e+ e- > chic0(1|3P01) c c~ / z t t~ b b~ QED=2', 'g g > etab(1|1S01) g / t t~',
    'u g > etab(1|1S01) u / t t~', 'e+ e- > chic0(1|3P01) Jpsi(1|3P18) g')]
INDUCED = [x + ' / t t~ [sqrvirt=QCD]' for x in ('Upsilon(1|3S11) > etac(1|1S01) a QED=1',
    'chib0(1|3P01) > Jpsi(1|3S11) a QED=1', 'chib0(1|3P01) > hc(1|1P11) a QED=1', 'chib0(1|3P01) > etac(1|1P18) g QED=0',
    'hb(1|1P11) > Jpsi(1|3P08) g QED=0', 'a g > hc(1|1P11) etab(1|1P18) QED=1')]
VCBIND = [x + NT + ' [sqrvirt=QCD]' for x in ('u d~ > B*c+(1|3S18)', 'u d~ > B*c+(1|3S18) a', 'B*c+(1|3S18) > u d~')]
LEPTON = [x + ' [virt=QCD]' for x in ('u u~ > Ps(1|3S1)', 'u u~ > Ps(2|3P0)', 'u u~ > Ps(2|3P1)')]


class Grab(logging.Handler):
    def __init__(self):
        logging.Handler.__init__(self, logging.INFO)
        self.out = []

    def emit(self, r):
        self.out.append((r.levelname, r.getMessage()))


def main(group, sel):
    import time
    procs = dict(stock=STOCK, vcb=VCB, bench=BENCH, lepton=LEPTON, induced=INDUCED, vcbind=VCBIND)[group]
    model = os.path.join(W, 'models', 'loop_sm_onia-' + dict(stock='c_mass', vcb='c_mass_vcb', bench='c_mass', lepton='lepton_masses', induced='c_mass', vcbind='c_mass_vcb')[group])
    path = os.path.join(HERE, 'data', 'survey_%s.json' % group)
    grab = Grab()
    lg = logging.getLogger('madgraph')
    lg.addHandler(grab)
    lg.setLevel(logging.INFO)
    cmd = mi.MasterCmd()
    cmd.exec_cmd('import model ' + model)
    done = json.load(open(path)) if os.path.exists(path) else {}
    for i, p in enumerate(procs):
        if sel and i not in sel:
            continue
        if not sel and p in done:
            continue
        t = time.time()
        head, orders = (p[:p.index(' QED=')], p[p.index(' QED='):]) if ' QED=' in p else (p, '')
        line = p if '[' in p else head + NT + orders + ' [virt=QCD]'
        del grab.out[:], gxfilter.RECORDS[:]
        rec = dict(command=line)
        try:
            cmd.exec_cmd('generate ' + line)
        except BaseException as e:
            rec['error'] = '%s: %s' % (type(e).__name__, str(e)[:400])
        rec.update(amplitudes=list(gxfilter.RECORDS), seconds=round(time.time() - t, 1),
                   warnings=[m for l, m in grab.out if l != 'INFO'],
                   contributing=[m for l, m in grab.out if 'Contributing diagrams' in m])
        rec['warned'] = any('are discarded because they are not pure' in m for m in rec['warnings'])
        done[p] = rec
        json.dump(done, open(path, 'w'), indent=1)
        print('SURVEY %2d %-52s warned %s | %s' % (i, p, rec['warned'], rec.get('error') or ' ; '.join(
            '%d Born, %d -> %d loops, dropped %s' % (a['born'], a['before'], a['default'], a['dropped'])
            for a in rec['amplitudes'])), flush=True)


main(sys.argv[1], [int(x) for x in sys.argv[2:]])
