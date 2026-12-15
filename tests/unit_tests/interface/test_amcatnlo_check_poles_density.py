"""The launch's reading of check_poles.log with the density-matrix elements.

With density_weights, check_poles checks the poles of the helicity sum and
then, at the same points, of each element of the density matrix (lines
ending with 'density element k <label>'). The launch applies its 10% rule
to the helicity sum and to each element separately: a single element that
fails everywhere is only 1/16 of the checks, and must stop the run too.
"""

import os
import tempfile
import unittest

from madgraph.interface import amcatnlo_run_interface as run_interface


def element_line(status, k, label, dev=1e-12):
    return (' %s  0.100E-04  deviation  %.3E  density element %3d %s'
            % (status, dev, k, label))


class TestCheckPolesDensity(unittest.TestCase):
    def parse(self, lines):
        command = object.__new__(run_interface.aMCatNLOCmd)
        command.stop_for_runweb = True
        command.force_run = True
        with tempfile.NamedTemporaryFile('w', suffix='.log',
                                         delete=False) as stream:
            stream.write('\n'.join(lines) + '\n')
            path = stream.name
        self.addCleanup(os.remove, path)
        return command.parse_check_poles_log(path)

    def points(self, n, failing_element=None, failing_points=0):
        lines = []
        for i in range(n):
            lines.append(' PASSED   1.0000000000000001E-005')
            for k, label in ((1, 'dens rho_1_1'), (2, 'dens Re_rho_1_2'),
                             (3, 'dens Im_rho_1_2')):
                bad = k == failing_element and i < failing_points
                lines.append(element_line('FAILED' if bad else 'PASSED',
                                          k, label, 1e-3 if bad else 1e-12))
        lines.append(' NUMBER OF POINTS PASSING THE CHECK %d' % n)
        lines.append(' DENSITY ELEMENTS: CHECKS PASSING %d, FAILING 0' % (3 * n))
        return lines

    def test_all_elements_pass(self):
        self.parse(self.points(20))

    def test_one_element_failing_everywhere_stops(self):
        # 20 of 80 checks (25%) overall, but 100% of element 2
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'Re_rho_1_2'):
            self.parse(self.points(20, failing_element=2,
                                   failing_points=20))

    def test_one_element_failing_at_few_points_passes(self):
        # 2 of 20 points (10%) of one element: not above the 10% rule
        self.parse(self.points(20, failing_element=3, failing_points=2))

    def test_element_lines_do_not_count_for_the_helicity_sum(self):
        # elements all fail, the helicity sum passes: the run must stop
        # on the elements, not pass on the helicity-sum count
        lines = [l.replace('PASSED  0.100E-04', 'FAILED  0.100E-04')
                 if 'density element' in l else l for l in self.points(5)]
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'density-matrix element'):
            self.parse(lines)

    def test_without_density_lines_unchanged(self):
        self.parse([' PASSED   1.0000000000000001E-005'] * 19 +
                   [' FAILED   1.0000000000000001E-005'])
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'Poles do not cancel'):
            self.parse([' PASSED   1.0000000000000001E-005'] * 8 +
                       [' FAILED   1.0000000000000001E-005'] * 2)


if __name__ == '__main__':
    unittest.main()
