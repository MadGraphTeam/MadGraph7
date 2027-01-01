"""Shared setup of frames.py and ward.py (2 -> 2 S-wave virtuals): the
processes, their standalone outputs, the saved points and a driver runner.

The outputs are written with the MadGraph CLI through
tools/onia_loop_check.py (ml_points_driver: SLOOPMATRIX_THRES and
ONIA_IR_POLES at given physical momenta), with TIRust (MLReductionLib 9).
The cases of tools/onia_loop_validate.py take their definition and their
saved points from docs/benchmarkfolder/data/raw/validate.json; the others
(the MG5 2.5.5 comparison of research/mg255_swave, b and t excluded) take
the points of the same generator (tools/tirust_benchmark_points.py, default
seed) at sqrt(s) = 20 GeV. Every result file stores its momenta.
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'tools'))

import onia_loop_check as olc  # noqa: E402
import onia_loop_validate as olv  # noqa: E402

VALIDATE_JSON = os.path.join(REPO, 'docs', 'benchmarkfolder', 'data', 'raw', 'validate.json')
# parallel jobs of make (the host is shared); tools/onia_loop_check.py uses 8
MAKE_JOBS = int(os.environ.get('SW22_MAKE_JOBS', '2'))


def _make(pdir, target, makefile=None):
    """onia_loop_check.make with MAKE_JOBS parallel jobs."""
    cmd = ['make', '-j', str(MAKE_JOBS), 'SHELL=%s' % shutil.which('bash')]
    if makefile:
        cmd += ['-f', makefile]
    cmd.append(target)
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        status = subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT)
    if status:
        raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = _make


def _validate_case(name, kind):
    case = olv.CASES[name]
    return dict(process=case['process'], model=case.get('model', 'loop_sm_onia-c_mass'),
                masses=case.get('masses'), energy=case['energy'], mu=case.get('mu'),
                points='validate', kind=kind)


def _new_case(process, kind, energy=20.):
    return dict(process=process, model='loop_sm_onia-c_mass', masses=None, energy=energy,
                mu=None, points='generated', kind=kind)


# kind: the bound states and what the Ward check replaces
CASES = {
    # tools/onia_loop_validate.py (b and t in the loops at the masses of
    # loop_sm_onia-c_mass; e+ e-: m_c = 1.5 GeV, Z, b, t excluded)
    'gg_psi_g': _validate_case('gg_psi_g', 'colour singlet 3S1'),
    'gg_etac8_g': _validate_case('gg_etac8_g', 'colour octet 1S0'),
    'gg_psi8_g': _validate_case('gg_psi8_g', 'colour octet 3S1'),
    'ee_etac_a': _validate_case('ee_etac_a', 'colour singlet 1S0, external photon'),
    'ee_psi_etac': _validate_case('ee_psi_etac', 'two colour singlets'),
    # the 2.5.5 comparison (research/mg255_swave) and a quark-initiated octet
    'gg_etac_g': _new_case('g g > etac(1|1S01) g / t t~ b b~ [virt=QCD]', 'colour singlet 1S0'),
    'uu_etac_g': _new_case('u u~ > etac(1|1S01) g / t t~ b b~ [virt=QCD]', 'colour singlet 1S0'),
    'gu_etac_u': _new_case('g u > etac(1|1S01) u / t t~ b b~ [virt=QCD]', 'colour singlet 1S0'),
    'uu_psi8_g': _new_case('u u~ > Jpsi(1|3S18) g / t t~ b b~ [virt=QCD]', 'colour octet 3S1'),
}


def tirust_revision():
    try:
        text = open(os.path.join(REPO, 'HEPTools', 'tirust', 'Cargo.toml')).read()
    except OSError:
        return None
    found = re.search(r'rev = "([0-9a-f]+)"', text)
    return found.group(1) if found else None


def git_revision():
    return olv.git_revision()


def prepare(name, work):
    """The output of case `name` in work/name (generated once), its P*
    directory, the driver built, and the masses of the physical legs."""
    case = CASES[name]
    outdir = os.path.join(os.path.abspath(work), name)
    regenerate = os.path.isdir(outdir) and not os.path.isdir(os.path.join(outdir, 'SubProcesses'))
    outdir = olc.output_process(case['model'], case['process'], outdir, regenerate=regenerate)
    pdir = olc.subprocess_dir(outdir)
    if case['masses']:
        olc.set_masses(outdir, case['masses'])
    olc.build_driver(pdir)
    return outdir, pdir, olc.driver_masses(pdir)


def points(name, masses, count):
    """The first `count` points of case `name` and their origin."""
    case = CASES[name]
    if case['points'] == 'validate':
        record = [r for r in json.load(open(VALIDATE_JSON)) if r['name'] == name][0]
        if [round(m, 12) for m in record['masses']] != [round(m, 12) for m in masses]:
            raise RuntimeError('%s: masses %s differ from validate.json %s'
                               % (name, masses, record['masses']))
        return record['momenta'][:count], 'data/raw/validate.json (saved at %s)' % record.get('revision')
    pts = olc.points_lib.generate_points(masses[2:], count=count, energy=case['energy'],
                                         incoming_masses=tuple(masses[:2]))
    return [p['momenta'] for p in pts], 'tirust_benchmark_points seed %d, sqrt(s) = %g' % (
        olc.points_lib.DEFAULT_SEED, case['energy'])


def scale(name):
    """mu_R: the case's, else its nominal sqrt(s) (the same in every frame)."""
    case = CASES[name]
    return case['mu'] if case['mu'] else case['energy']


def run(pdir, momenta, mu, env=None, timeout=None):
    """Evaluate the driver at the points (physical momenta) without warm-up
    (bound-state outputs have no helicity filter, HelicityFilterLevel 0, so
    no initialisation phase), with extra environment variables. Returns the
    results (as onia_loop_check.run_points) and the driver's stdout."""
    lines = [str(len(momenta))]
    for p in momenta:
        lines.append('%.17e' % mu)
        lines.extend(' '.join('%.17e' % c for c in v) for v in p)
    environ = dict(os.environ)
    environ.pop('SW22_WARD', None)
    environ.update(env or {})
    proc = subprocess.run([os.path.join(pdir, 'ml_points_driver')], cwd=pdir, env=environ,
                          input='\n'.join(lines) + '\n', capture_output=True, text=True,
                          timeout=timeout)
    if proc.returncode:
        raise RuntimeError('ml_points_driver failed:\n%s\n%s' % (proc.stdout[-2000:],
                                                                 proc.stderr[-2000:]))
    results = []
    for line in proc.stdout.splitlines():
        if not line.startswith('RESULT'):
            continue
        f = line.split()
        born, fin, sp, dp = (float(x) for x in f[2:6])
        ao2pi = float(f[8])
        norm = born * ao2pi
        pred1, pred2 = float(f[11]), float(f[12])
        nan = float('nan')
        results.append(dict(born=born, finite=fin, single=sp, double=dp,
                            accuracy=float(f[6]), ret_code=int(f[7]), ao2pi=ao2pi,
                            mu=float(f[9]), time=float(f[10]),
                            predicted_single=pred1, predicted_double=pred2,
                            predicted_single_norm=pred1 / norm if norm else nan,
                            predicted_double_norm=pred2 / norm if norm else nan,
                            finite_norm=fin / norm if norm else nan,
                            single_norm=sp / norm if norm else nan,
                            double_norm=dp / norm if norm else nan))
    if len(results) != len(momenta):
        raise RuntimeError('ml_points_driver gave %d results for %d points:\n%s'
                           % (len(results), len(momenta), proc.stdout[-2000:]))
    return results, proc.stdout


def set_mode(outdir, mode):
    """CTModeRun of the output (1: double precision, both loop directions
    not compared; 4: quadruple precision; -1: MadLoop's default)."""
    olc.set_reduction(outdir, [9], {'CTModeRun': str(mode)})


def header(name, masses, momenta, origin):
    case = CASES[name]
    return dict(case=name, process=case['process'], model=case['model'], kind=case['kind'],
                card_masses=case['masses'], masses=masses, energy=case['energy'],
                mu=scale(name), points_origin=origin, momenta=momenta,
                revision=git_revision(), tirust=tirust_revision())
