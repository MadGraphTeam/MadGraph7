################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The SIMD pages of a batch of several flavours (backend/simd/FlavorPages.h).

Large batches are sorted into pages of one flavour, which are faster. Small
batches keep their order, unless sorting them adds no page. The kernels of
--hel_recycling only take pages of one flavour: there every batch is sorted
(backend/common/HelRecyclingBuild.h). The matrix elements must not depend on it."""

import concurrent.futures
import ctypes
import glob
import math
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest

import madgraph.interface.master_interface as MGCmd
import madgraph.various.misc as misc

pjoin = os.path.join
MG5DIR = os.path.abspath(pjoin(os.path.dirname(__file__), *[os.pardir] * 3))
SIMD_DIR = pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                 'backend', 'simd')

# keys of umami.h
IN_MOMENTA, IN_FLAVOR_INDEX = 0, 2
OUT_MATRIX_ELEMENT = 0


def _min_pages_per_added_page():
    with open(pjoin(SIMD_DIR, 'FlavorPages.h')) as stream:
        return int(re.search(r'min_pages_per_added_page = (\d+);',
                             stream.read()).group(1))


def _matrix_elements(library, card, batches):
    """|M|^2 of the events of each batch [(point, extended flavour id), ...],
    with the kernels of a library at a param_card."""
    umami = ctypes.CDLL(library)
    handle = ctypes.c_void_p()
    status = umami.umami_initialize(ctypes.byref(handle), card.encode())
    assert status == 0, 'umami_initialize: %s' % status
    size = ctypes.c_size_t
    results = []
    for batch in batches:
        count, legs = len(batch), len(batch[0][0])
        momenta = (ctypes.c_double * (4 * legs * count))(*[
            point[leg][mu] for mu in range(4) for leg in range(legs)
            for point, unused in batch])
        flavor = (ctypes.c_int * count)(*[flavor for unused, flavor in batch])
        values = (ctypes.c_double * count)()
        status = umami.umami_matrix_element(
            handle, size(count), size(count), size(0),
            size(2), (ctypes.c_int * 2)(IN_MOMENTA, IN_FLAVOR_INDEX),
            (ctypes.c_void_p * 2)(*map(ctypes.addressof, (momenta, flavor))),
            size(1), (ctypes.c_int * 1)(OUT_MATRIX_ELEMENT),
            (ctypes.c_void_p * 1)(ctypes.addressof(values)))
        assert status == 0, 'umami_matrix_element: %s' % status
        results.append(list(values))
    umami.umami_free(handle)
    return results


@unittest.skipUnless(misc.which('c++'), 'requires a C++ compiler')
class TestMadMatrixFlavorPages(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mg7_flavor_pages_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _assign_pages(self, flavor_count, page_size, batches):
        """[(number of lanes, permutation)] of assign_pages for each batch, a
        tuple (extended flavour ids or None, count, one_flavor_only)."""
        source = pjoin(self.tmpdir, 'pages.cc')
        with open(source, 'w') as stream:
            stream.write('''#include "FlavorPages.h"
#include <iostream>
int main()
{
  std::size_t given, count;
  bool one_flavor_only;
  while( std::cin >> given >> count >> one_flavor_only )
  {
    std::vector<unsigned int> ids( count );
    if( given ) for( auto& id : ids ) std::cin >> id;
    std::vector<std::size_t> permutation( 3 ); // of an earlier batch
    std::cout << madmatrix::assign_pages<FLAVORS>( given ? ids.data() : nullptr, count, PAGE, one_flavor_only, permutation );
    for( const std::size_t lane : permutation ) std::cout << " " << lane;
    std::cout << "\\n";
  }
}
''')
        executable = pjoin(self.tmpdir, 'pages')
        subprocess.check_call([
            'c++', '-std=c++20', '-Wall', '-Wextra', '-Werror',
            '-DFLAVORS=%d' % flavor_count, '-DPAGE=%d' % page_size,
            '-I' + SIMD_DIR, source, '-o', executable])
        lines = []
        for ids, count, one_flavor_only in batches:
            lines.append('%d %d %d' % (ids is not None, count, one_flavor_only))
            lines.append(' '.join(map(str, ids or ())))
        output = subprocess.check_output(
            [executable], input='\n'.join(lines).encode()).decode()
        result = [list(map(int, line.split())) for line in output.splitlines()]
        self.assertEqual(len(result), len(batches))
        return [(row[0], row[1:]) for row in result]

    def _check_one_flavor_pages(self, ids, flavor_count, page_size, lanes,
                                permutation):
        self.assertEqual(len(permutation), len(ids))
        self.assertEqual(len(set(permutation)), len(ids))
        self.assertLess(max(permutation), lanes)
        pages = {}
        for flavor_id, lane in zip(ids, permutation):
            pages.setdefault(lane // page_size, set()).add(
                flavor_id % flavor_count)
        self.assertEqual(sorted(pages), list(range(lanes // page_size)))
        self.assertTrue(all(len(flavors) == 1 for flavors in pages.values()))
        # umami.cc fills an incomplete page with its first event
        self.assertTrue(set(range(0, lanes, page_size)) <= set(permutation))

    @staticmethod
    def _batch(events_per_flavor, crossings):
        """Extended flavour ids in random order, for the numbers of events of
        each flavour."""
        flavor_count = len(events_per_flavor)
        ids = [random.randrange(crossings) * flavor_count + flavor
               for flavor, events in enumerate(events_per_flavor)
               for unused in range(events)]
        random.shuffle(ids)
        return ids

    def test_batches_are_sorted_when_it_adds_few_pages(self):
        random.seed(7)
        few = _min_pages_per_added_page()
        half = few // 2
        for flavor_count, page in ((2, 2), (6, 4), (24, 16)):
            others = [0] * (flavor_count - 2)
            # numbers of events of each flavour, and if the batch is sorted
            cases = [
                # one flavour: nothing to sort
                ([3 * page + 1, 0] + others, False),
                # small batches: one page becomes two, or one per flavour
                ([1, 1] + others, False),
                ([1] * flavor_count, False),
                # only complete pages: no page is added
                ([page, page] + others, True),
                # one more page than few pages, and than few + 1 pages
                ([half * page + 1, half * page - 1] + others, False),
                ([half * page + page + 1, half * page - 1] + others, True),
                # an incomplete page of each flavour in a large batch
                ([2 * few * page + 1] * flavor_count, True)]
            batches = []
            for events, unused in cases:
                ids = self._batch(events, crossings=5)
                batches.extend([(ids, len(ids), False), (ids, len(ids), True)])
            batches.append((None, few * page + 1, False))
            layouts = self._assign_pages(flavor_count, page, batches)
            self.assertEqual(layouts.pop(), ((few + 1) * page, []))
            for index, (events, is_sorted) in enumerate(cases):
                ids = batches[2 * index][0]
                for recycling, (lanes, permutation) in enumerate(
                        layouts[2 * index:2 * index + 2]):
                    with self.subTest(events=events, page=page,
                                      recycling=bool(recycling)):
                        if is_sorted or (recycling and max(events) < len(ids)):
                            self.assertEqual(lanes, page * sum(
                                -(-number // page) for number in events))
                            self._check_one_flavor_pages(
                                ids, flavor_count, page, lanes, permutation)
                        else:
                            self.assertEqual(permutation, [])
                            self.assertEqual(lanes, -(-len(ids) // page) * page)

    @staticmethod
    def _massless_point(nfinal, energy):
        """Momenta (E, px, py, pz) of a massless 2 > nfinal point (RAMBO)."""
        momenta = []
        for unused in range(nfinal):
            cos, phi = random.uniform(-1., 1.), random.uniform(0., 2 * math.pi)
            sin = math.sqrt(1. - cos * cos)
            size = -math.log(random.random() * random.random())
            momenta.append([size, size * sin * math.cos(phi),
                            size * sin * math.sin(phi), size * cos])
        total = [sum(column) for column in zip(*momenta)]
        mass = math.sqrt(total[0] ** 2 - sum(x * x for x in total[1:]))
        boost = [-x / mass for x in total[1:]]
        gamma, scale = total[0] / mass, energy / mass
        beam = energy / 2.
        point = [[beam, 0., 0., beam], [beam, 0., 0., -beam]]
        for vector in momenta:
            product = sum(b * x for b, x in zip(boost, vector[1:]))
            point.append([scale * (gamma * vector[0] + product)] + [
                scale * (x + b * (vector[0] + product / (1. + gamma)))
                for b, x in zip(boost, vector[1:])])
        return point

    def _check_batches_of_several_flavors(self, hel_recycling):
        """An event has the same |M|^2 alone, in a small batch and in a large
        one, whatever the flavours of the other events."""
        output = pjoin(self.tmpdir, 'epemj')
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        for line in ('set automatic_html_opening False --no_save',
                     'generate p p > e+ e- j',
                     'output standalone %s -f --hel_recycling=%s'
                     % (output, hel_recycling)):
            cmd.exec_cmd(line, errorhandling=False, printcmd=False,
                         precmd=True, postcmd=True)
        process, = glob.glob(pjoin(output, 'SubProcesses', 'P*_epemQ'))
        self.assertEqual(
            os.path.exists(pjoin(process, 'HelRecycling.inc')), hel_recycling)
        subprocess.check_call(['make', 'BACKEND=auto', 'FPTYPE=d'], cwd=process,
                              stdout=subprocess.DEVNULL)
        library, = [path for path in glob.glob(pjoin(output, 'lib', '*.so'))
                    if os.path.basename(process) in path]
        if '_scalar_' in library:
            self.skipTest('no SIMD backend on this machine')
        width = int(re.search(r'_simd_(\d+)|$', library).group(1) or 256) // 64
        text = ''
        for name in ('ProcessData.h', 'ProcessTables.h', 'CPPProcess.h'):
            with open(pjoin(process, name)) as stream:
                text += stream.read()
        flavors, crossings = [
            int(re.search(r'\b%s = (\d+)' % name, text).group(1))
            for name in ('nmaxflavor', 'ncross')]
        self.assertGreater(flavors, 1)
        # sorting adds at most one page per flavour
        large = (_min_pages_per_added_page() * flavors + 1) * width

        random.seed(11)
        # neighbours of different flavours, so mixed pages unless the batch is
        # sorted, which the plain kernels do not do for the small one: it would
        # add a page, even with two flavours
        events = [(self._massless_point(3, 500.),
                   random.randrange(crossings) * flavors + event % flavors)
                  for event in range(large + 3)]
        batches = [events[:count]
                   for count in (2 * width + 2, large, large + 3)]
        # in a process of its own: a kernel that is given a page of several
        # flavours, and cannot evaluate it, aborts
        with concurrent.futures.ProcessPoolExecutor(
                1, multiprocessing.get_context('fork')) as executor:
            results = executor.submit(
                _matrix_elements, library,
                pjoin(output, 'Cards', 'param_card.dat'),
                [[event] for event in events] + batches).result()
        alone = [value for value, in results[:len(events)]]
        self.assertTrue(all(value > 0. for value in alone))
        for batch in results[len(events):]:
            for event, (value, expected) in enumerate(zip(batch, alone)):
                self.assertAlmostEqual(
                    value, expected, delta=1e-11 * expected,
                    msg='event %d of a batch of %d' % (event, len(batch)))

    def test_batches_of_several_flavors(self):
        self._check_batches_of_several_flavors(hel_recycling=False)

    def test_batches_of_several_flavors_with_hel_recycling(self):
        self._check_batches_of_several_flavors(hel_recycling=True)
