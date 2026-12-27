"""The colour and spin algebra of an NLO Born library (backend/common/NloBorn.cc)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.unit_tests.iolibs.test_madmatrix_dual import cpu_backends

# Every output of the library for the points of a request and their flavours, called
# one, three and all of them at a time, the last time with a point that is not a
# number in the middle
EVALUATE = r'''
import ctypes, json, re, sys
from ctypes import byref, c_double, c_int, c_size_t, c_void_p
library, header, card, request = sys.argv[1:]
keys, text = {}, re.sub(r'//.*', '', re.sub(r'/\*.*?\*/', '', open(header).read(), flags=re.S))
for body in re.findall(r'enum\s*\w*\s*\{(.*?)\}', text, re.S):
    value = -1
    for item in filter(None, map(str.strip, body.split(','))):
        name, _, given = item.partition('=')
        value = int(given, 0) if given.strip() else value + 1
        keys[name.strip()] = value
lib, handle = ctypes.CDLL(library), c_void_p()
assert lib.umami_initialize(byref(handle), card.encode()) == 0


def meta(name, size=1):
    result = (c_int * size)()
    assert lib.umami_get_meta(keys['UMAMI_META_' + name], result) == 0, name
    return list(result)


count = {name: meta(name)[0] for name in ('PARTICLE_COUNT', 'HELICITY_COUNT', 'COLOR_COUNT', 'COLOR_LINK_COUNT',
                                          'SPIN_LEG_COUNT', 'SQUARED_ORDER_COUNT', 'AMPLITUDE_ORDER_COUNT', 'DIAGRAM_COUNT')}
legs, rows, colors, links, spins, squares, orders, diagrams = count.values()
sizes = {'MATRIX_ELEMENT': 1, 'SQUARED_ORDERS': squares, 'COLOR_CORRELATED': squares * links,
         'HELICITY_FLIP': 2 * squares * spins, 'HELICITY_MATRIX_ELEMENTS': orders * rows,
         'COLOR_FLOW_WEIGHTS': colors, 'COLOR_AMPLITUDES': 2 * rows * orders * colors,
         'DIAGRAM_AMP2': diagrams}
sizes = {name: size for name, size in sizes.items() if size}
pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for a in arrays])
inputs = ('UMAMI_IN_MOMENTA', 'UMAMI_IN_ALPHA_S', 'UMAMI_IN_FLAVOR_INDEX')


def call(events, names, e=None):
    points, flavours = zip(*events)
    n = len(points)
    keys_in = inputs + ('UMAMI_IN_G_EW',) * (e is not None)
    given = [(c_double * (4 * legs * n))(*[p[i][k] for k in range(4) for i in range(legs) for p in points]),
             (c_double * n)(*[0.11 + 0.001 * i for i in range(n)]), (c_int * n)(*flavours)]
    if e is not None:
        given.append((c_double * n)(*e))
    arrays = [(c_double * (sizes[name] * n))() for name in names]
    code = lib.umami_matrix_element(
        handle, c_size_t(n), c_size_t(n), c_size_t(0), c_size_t(len(given)),
        (c_int * len(given))(*[keys[i] for i in keys_in]),
        pointers(given), c_size_t(len(names)), (c_int * len(names))(*[keys['UMAMI_OUT_' + i] for i in names]),
        pointers(arrays))
    assert code == 0, code
    return [{name: list(array)[i::n] for name, array in zip(names, arrays)} for i in range(n)]


points = json.load(open(request))
bad = [[float('nan')] * 4] * legs, points[2][1]
report = {'counts': count, 'helicities': meta('HELICITIES', rows * legs), 'spin_legs': meta('SPIN_LEGS', spins),
          'diagonal': meta('AMPLITUDE_ORDER_SQUARES', orders),
          'all': call(points, list(sizes)), 'with_bad': call(points[:2] + [bad] + points[3:], list(sizes)),
          'three': call(points[:3], list(sizes)), 'one': call(points[:1], list(sizes)),
          'alone': {name: call(points, [name]) for name in sizes}}
if squares > 1:
    # the electric coupling of the card times another factor for every event
    alpha = c_double()
    assert lib.umami_get_parameter(handle, b'aEWM1', byref(alpha), None) == 0
    report['e_factors'] = [2. - 0.3 * i for i in range(len(points))]
    report['e_powers'] = meta('SQUARED_ORDER_POWERS', 2 * squares)[squares:]
    report['at_e'] = call(points, list(sizes), [f * (4 * 3.141592653589793 / alpha.value)**0.5
                                                for f in report['e_factors']])
print('\nREPORT' + json.dumps(report), flush=True)
'''


def massless_points(number):
    """Points of a 2 > 3 process of massless particles, at 500 GeV"""
    import math
    import random
    generator, points = random.Random(3), []
    while len(points) < number:
        # two energies and an orientation
        x1, x2 = generator.uniform(0.35, 0.9), generator.uniform(0.35, 0.9)
        x3 = 2 - x1 - x2
        if not 0.3 < x3 < 0.95:
            continue
        cosine = 1 - 2 * (x1 + x2 - 1) / (x1 * x2)
        sine = math.sqrt(1 - cosine**2)
        final = [[x1, 0., 0., x1], [x2, x2 * sine, 0., x2 * cosine]]
        final.append([x3, -x2 * sine, 0., -x1 - x2 * cosine])
        for a, b in ((1, 3), (1, 2), (2, 3)):
            angle = generator.uniform(0.4, 1.2)
            for p in final:
                p[a], p[b] = (math.cos(angle) * p[a] - math.sin(angle) * p[b],
                              math.sin(angle) * p[a] + math.cos(angle) * p[b])
        points.append([[250., 0., 0., 250.], [250., 0., 0., -250.]] + [[250. * k for k in p] for p in final])
    return points


class TestNloBornLibrary(unittest.TestCase):
    """The Born, its colour correlations and helicity-flip interferences, the
    squares of every helicity and the colour flows of a library, against the same
    sums done here on the colour amplitudes the library returns; in the scalar
    library and in one for every SIMD backend of this machine"""

    def expected(self, report, event, data):
        """The outputs of an event, from its colour amplitudes, up to the normalisation"""
        from collections import defaultdict
        n, colors = report['counts'], report['counts']['COLOR_COUNT']
        rows, orders = n['HELICITY_COUNT'], n['AMPLITUDE_ORDER_COUNT']
        values, legs = event['COLOR_AMPLITUDES'], n['PARTICLE_COUNT']
        at = lambda h, m, c: values[h + rows * (m + orders * c)]
        amplitude = [[[complex(at(h, m, c), at(h, m, c + colors)) for c in range(colors)]
                      for m in range(orders)] for h in range(rows)]
        helicity = [tuple(report['helicities'][legs * h:legs * (h + 1)]) for h in range(rows)]
        diagonal = report['diagonal']
        square = lambda m, k: (diagonal[m] if m == k else
                               next(s for s in range(n['SQUARED_ORDER_COUNT']) if s not in diagonal))

        def product(matrix, a, b):
            """sum_ij C_ij a_j b_i^*, C packed with its off-diagonal entries doubled"""
            total, p = 0., 0
            for i in range(colors):
                for j in range(i, colors):
                    total += matrix[p] * 0.5 * (a[j] * b[i].conjugate() + a[i] * b[j].conjugate())
                    p += 1
            return total

        result = {name: defaultdict(float) for name in event}
        for h, row in enumerate(amplitude):
            for m in range(orders):
                result['HELICITY_MATRIX_ELEMENTS'][m + orders * h] = product(data['born'], row[m], row[m]).real
                for c in range(colors):
                    result['COLOR_FLOW_WEIGHTS'][c] += abs(row[m][c])**2
                for k in range(orders):
                    s = square(m, k)
                    result['SQUARED_ORDERS'][s] += product(data['born'], row[m], row[k]).real
                    for l, matrix in enumerate(data['links']):
                        result['COLOR_CORRELATED'][s + n['SQUARED_ORDER_COUNT'] * l] += \
                            product(matrix, row[m], row[k]).real
                    for l, leg in enumerate(report['spin_legs']):
                        if helicity[h][leg - 1] != helicity[0][leg - 1]:
                            continue
                        flipped = list(helicity[h])
                        flipped[leg - 1] *= -1
                        value = product(data['born'], amplitude[helicity.index(tuple(flipped))][m], row[k])
                        index = s + n['SQUARED_ORDER_COUNT'] * l
                        result['HELICITY_FLIP'][index] += value.real
                        result['HELICITY_FLIP'][index + n['SQUARED_ORDER_COUNT'] * len(report['spin_legs'])] += value.imag
        result['MATRIX_ELEMENT'][0] = sum(result['SQUARED_ORDERS'].values())
        return result

    def compare(self, event, reference, tolerance, message):
        """Two sets of outputs of an event, each output relative to its largest entry"""
        for name, values in event.items():
            scale = max(abs(v) for v in reference[name])
            self.assertGreater(scale, 0., name)
            worst = max(abs(a - b) for a, b in zip(values, reference[name])) / scale
            self.assertLess(worst, tolerance, '%s: %s' % (message, name))  # false for a NaN

    def evaluate(self, root, process, backend, precisions, recycled):
        """Build the library of a backend in each precision and evaluate the
        points: {(backend, precision): report}"""
        reports = {}
        for precision in precisions:
            built = subprocess.run(['make', '-j4', 'lib', 'USEBUILDDIR=1', 'BACKEND=' + backend, 'FPTYPE=' + precision,
                                    'NLO_REAL_STRICT=1'], cwd=process, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
            library, = [path for path in (root / 'lib').glob('libmadmatrix_*_%s_%s.so' % (backend, precision))
                        if 'common' not in path.name]
            run = subprocess.run([sys.executable, '-c', EVALUATE, str(library), str(process / 'umami.h'),
                                  str(root / 'Cards' / 'param_card.dat'), str(root / 'points.json')],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            line, = [line for line in run.stdout.splitlines() if line.startswith('REPORT')]
            # the recycled code is there if asked for, and never says it was not used
            self.assertEqual(b'calculate_all_jamps' in library.read_bytes(), recycled)
            self.assertNotIn('recycling', run.stdout.replace(line, '') + run.stderr)
            reports[backend, precision] = json.loads(line[len('REPORT'):])
        return reports

    def check(self, process_line, squares, precisions, flavours=1, recycling=(False,)):
        """The libraries of a process for each value of recycling, on events that
        go through its flavours; squares: the number of its squared orders"""
        from madgraph.interface.master_interface import MasterCmd
        from madmatrix import hel_recycling_filter, nlo_born
        if not shutil.which('make') or not shutil.which('g++'):
            self.skipTest('needs make and g++')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'output'
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save', 'import model sm', 'define q = u d',
                            'generate ' + process_line, 'output standalone %s -nojpeg --hel_recycling=%s'
                            % (root, True in recycling)):
                interface.exec_cmd(command, errorhandling=False, printcmd=False, precmd=True, postcmd=True)
            matrix_element, = interface._curr_matrix_elements.get_matrix_elements()
            process, = [path for path in (root / 'SubProcesses').glob('P*') if path.is_dir()]
            (process / 'NloBornData.h').write_text(
                nlo_born.header_text(nlo_born.library_data(matrix_element, correlated=True)))
            # the probe of the output was built without this header: it only knows one
            # helicity of each parity pair
            hel_recycling_filter.ProbeTree(str(root)).reset()
            data = {'born': [a / b for a, b in nlo_born.born_matrix(matrix_element)]}
            pairs = nlo_born.colour_pairs(nlo_born.leg_colours(matrix_element.get('processes')[0]))
            data['links'] = [[a / b for a, b in matrix] for matrix in
                             nlo_born.colour_correlation_matrices(matrix_element, pairs)]
            card = str(root / 'Cards' / 'param_card.dat')
            points = [(point, i % flavours) for i, point in enumerate(massless_points(max(5, 3 * flavours)))]
            (root / 'points.json').write_text(json.dumps(points))
            reports = {}
            for recycled in recycling:
                if True in recycling:
                    hel_recycling_filter.update(str(root), [card] if recycled else None,
                                                [str(process.relative_to(root))], library_tags=False)
                self.assertEqual((process / 'HelRecycling.inc').exists(), recycled)
                backends = [name for name, _, _ in cpu_backends()]
                with ThreadPoolExecutor(2) as pool:
                    for part in pool.map(lambda backend: self.evaluate(root, process, backend, precisions, recycled),
                                         backends):
                        reports.update({(recycled,) + key: report for key, report in part.items()})
        reference = reports[recycling[0], 'scalar', 'd']['all']
        self.assertEqual(len({'%.8e' % event['MATRIX_ELEMENT'][0] for event in reference}), len(points))
        for (recycled, backend, precision), report in reports.items():
            message = '%s%s %s' % ('recycled ' if recycled else '', backend, precision)
            counts = report['counts']
            self.assertEqual((counts['SQUARED_ORDER_COUNT'], report['spin_legs']), (squares, [5]))
            self.assertGreaterEqual(counts['COLOR_COUNT'], 4)
            for i, event in enumerate(report['all']):
                for values in [event] + report.get('at_e', [])[i:i + 1]:
                    expected = self.expected(report, values, data)
                    norm = values['SQUARED_ORDERS'][0] / expected['SQUARED_ORDERS'][0]
                    expected = {name: [norm * numbers[k] for k in range(len(event[name]))]
                                for name, numbers in expected.items() if name not in ('COLOR_AMPLITUDES', 'DIAGRAM_AMP2')}
                    self.compare({name: values[name] for name in expected}, expected, 1e-12, message)
                    self.assertAlmostEqual(sum(values['DIAGRAM_AMP2']), 1., 12, message)
                if 'at_e' in report:
                    scaled = [value * report['e_factors'][i]**power
                              for value, power in zip(event['SQUARED_ORDERS'], report['e_powers'])]
                    for value, correct in zip(report['at_e'][i]['SQUARED_ORDERS'], scaled):
                        self.assertAlmostEqual(value / correct, 1., 12, message)
                # the same event in other company, and one output at a time
                same = {'d': 1e-13, 'm': 1e-5, 'v': 1e-5}[precision]
                self.compare(event, reference[i], {'d': 1e-11, 'm': 1e-11, 'v': 1e-3}[precision], message + ' against scalar d')
                if i != 2:
                    self.compare(report['with_bad'][i], event, same, message + ' next to a bad point')
                if i < 3:
                    self.compare(report['three'][i], event, same, message + ' in a call of three')
                if i < 1:
                    self.compare(report['one'][i], event, same, message + ' alone')
                for name, events in report['alone'].items():
                    self.compare(events[i], event, same, message + ' one output')
            bad = report['with_bad'][2]
            self.assertNotEqual(bad['MATRIX_ELEMENT'][0], bad['MATRIX_ELEMENT'][0], message)

    def test_algebra(self):
        """u d > u d g with QCD and electroweak amplitudes"""
        self.check('u d > u d g QCD^2<=6 QED^2<=4', 3, 'dmv')

    def test_algebra_of_recycled_amplitudes(self):
        """q q > q q g, q = u d, in QCD, with and without helicity recycling: the
        SIMD pages of the plain library hold several flavours, those of the
        recycled one a single flavour and lanes without an event"""
        self.check('q q > q q g QCD=3 QED=0', 1, 'd', flavours=2, recycling=(False, True))


if __name__ == '__main__':
    unittest.main()
