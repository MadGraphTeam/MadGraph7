"""The colour and spin algebra of an NLO Born library (backend/common/NloBorn.cc)."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.unit_tests.iolibs.test_madmatrix_dual import cpu_backends

# Every output of the library for the points of a request, called one, three and all
# of them at a time, the last time with a point that is not a number in the middle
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
                                          'SPIN_LEG_COUNT', 'SQUARED_ORDER_COUNT', 'AMPLITUDE_ORDER_COUNT')}
legs, rows, colors, links, spins, squares, orders = count.values()
sizes = {'MATRIX_ELEMENT': 1, 'SQUARED_ORDERS': squares, 'COLOR_CORRELATED': squares * links,
         'HELICITY_FLIP': 2 * squares * spins, 'HELICITY_MATRIX_ELEMENTS': orders * rows,
         'COLOR_FLOW_WEIGHTS': colors, 'COLOR_AMPLITUDES': 2 * rows * orders * colors}
pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for a in arrays])
inputs = ('UMAMI_IN_MOMENTA', 'UMAMI_IN_ALPHA_S', 'UMAMI_IN_FLAVOR_INDEX')


def call(points, names):
    n = len(points)
    given = [(c_double * (4 * legs * n))(*[p[i][k] for k in range(4) for i in range(legs) for p in points]),
             (c_double * n)(*[0.11 + 0.01 * i for i in range(n)]), (c_int * n)()]
    arrays = [(c_double * (sizes[name] * n))() for name in names]
    code = lib.umami_matrix_element(
        handle, c_size_t(n), c_size_t(n), c_size_t(0), c_size_t(3), (c_int * 3)(*[keys[i] for i in inputs]),
        pointers(given), c_size_t(len(names)), (c_int * len(names))(*[keys['UMAMI_OUT_' + i] for i in names]),
        pointers(arrays))
    assert code == 0, code
    return [{name: list(array)[i::n] for name, array in zip(names, arrays)} for i in range(n)]


points = json.load(open(request))
bad = [[float('nan')] * 4] * legs
report = {'counts': count, 'helicities': meta('HELICITIES', rows * legs), 'spin_legs': meta('SPIN_LEGS', spins),
          'diagonal': meta('AMPLITUDE_ORDER_SQUARES', orders),
          'all': call(points, list(sizes)), 'with_bad': call(points[:2] + [bad] + points[3:], list(sizes)),
          'three': call(points[:3], list(sizes)), 'one': call(points[:1], list(sizes)),
          'alone': {name: call(points, [name]) for name in sizes}}
print('REPORT' + json.dumps(report))
'''


def massless_points():
    """Five points of a 2 > 3 process of massless particles, at 500 GeV"""
    import math
    import random
    generator, points = random.Random(3), []
    while len(points) < 5:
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
    squares of every helicity and the colour flows of u d > u d g with QCD and
    electroweak amplitudes, against the same sums done here on the colour
    amplitudes the library returns; in the scalar library and in one for every
    SIMD backend of this machine"""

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

    def test_algebra(self):
        from madgraph.interface.master_interface import MasterCmd
        from madmatrix import nlo_born
        make = shutil.which('make')
        if not make or not shutil.which('g++'):
            self.skipTest('needs make and g++')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'output'
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save', 'import model sm',
                            'generate u d > u d g QCD^2<=6 QED^2<=4', 'output standalone %s -nojpeg' % root):
                interface.exec_cmd(command, errorhandling=False, printcmd=False, precmd=True, postcmd=True)
            matrix_element, = interface._curr_matrix_elements.get_matrix_elements()
            process, = [path for path in (root / 'SubProcesses').glob('P*') if path.is_dir()]
            (process / 'NloBornData.h').write_text(
                nlo_born.header_text(nlo_born.library_data(matrix_element, correlated=True)))
            data = {'born': [a / b for a, b in nlo_born.born_matrix(matrix_element)]}
            pairs = nlo_born.colour_pairs(nlo_born.leg_colours(matrix_element.get('processes')[0]))
            data['links'] = [[a / b for a, b in matrix] for matrix in
                             nlo_born.colour_correlation_matrices(matrix_element, pairs)]
            (root / 'points.json').write_text(json.dumps(massless_points()))
            reports = {}
            for backend in [name for name, _, _ in cpu_backends()]:
                for precision in 'dv':
                    built = subprocess.run([make, '-j2', 'lib', 'USEBUILDDIR=1', 'BACKEND=' + backend, 'FPTYPE=' + precision,
                                            'NLO_REAL_STRICT=1'], cwd=process, capture_output=True, text=True)
                    self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
                    library, = [path for path in (root / 'lib').glob('libmadmatrix_*_%s_%s.so' % (backend, precision))
                                if 'common' not in path.name]
                    run = subprocess.run([sys.executable, '-c', EVALUATE, str(library), str(process / 'umami.h'),
                                          str(root / 'Cards' / 'param_card.dat'), str(root / 'points.json')],
                                         capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    reports[backend, precision] = json.loads(run.stdout.split('REPORT')[1])
        reference = reports['scalar', 'd']['all']
        for (backend, precision), report in reports.items():
            message = '%s %s' % (backend, precision)
            counts = report['counts']
            self.assertEqual((counts['AMPLITUDE_ORDER_COUNT'], counts['SQUARED_ORDER_COUNT'], report['spin_legs']),
                             (2, 3, [5]))
            self.assertGreaterEqual(counts['COLOR_COUNT'], 4)
            for i, event in enumerate(report['all']):
                expected = self.expected(report, event, data)
                norm = event['SQUARED_ORDERS'][0] / expected['SQUARED_ORDERS'][0]
                expected = {name: [norm * values[k] for k in range(len(event[name]))]
                            for name, values in expected.items() if name != 'COLOR_AMPLITUDES'}
                self.compare({name: event[name] for name in expected}, expected, 1e-12, message)
                # the same event in other company, and one output at a time
                same = {'d': 1e-13, 'v': 1e-5}[precision]
                self.compare(event, reference[i], {'d': 1e-11, 'v': 1e-3}[precision], message + ' against scalar d')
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


if __name__ == '__main__':
    unittest.main()
