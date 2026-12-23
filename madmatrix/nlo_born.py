"""The data of an NLO Born library (backend/common/NloBorn.h).

An NLO Born library is the MadMatrix library of the Born of an FKS process
directory. On top of what an LO library returns, it gives the colour-linked and
the spin-correlated Born, the square of every amplitude order at every helicity
row, the colour-flow weights and the colour amplitudes (the UMAMI 1.6 draft keys,
see dev/notes/nlo_madmatrix_born_phase3c.md). The colour algebra is done in C++
from NloBornData.h, which this module writes:

- the Born colour matrix and the matrix of every colour link, packed as the
  Fortran CF of born.f: the colour pairs i <= j, j running fastest, each
  off-diagonal entry doubled (it stands for (i, j) and (j, i)), as exact
  fractions;
- the legs that have a spin-correlated Born: the massless vector bosons, the
  only mothers whose spin correlation the FKS subtraction uses (sborncol_fsr
  and sborncol_isr in fks_singular.f);
- the amplitude order of each diagram, so that a caller can restore the
  coupling powers of the diagram weights of a library evaluated at unit
  couplings;
- a fingerprint of all of it, which the Born manifest repeats: the bridge checks
  the two against each other (UMAMI_META_COLOR_BASIS) when it loads the library.
"""

from __future__ import absolute_import

import hashlib
import json

from madgraph.iolibs import born_support


class NloBornDataError(Exception):
    """The Born cannot have the NLO Born outputs of MadMatrix."""


def born_matrix(matrix_element):
    """The packed Born colour matrix of a HELAS matrix element: the matrix of
    ColorData.h (colorMatrix over colorDenom), which NloBorn.cc checks."""

    color_matrix = matrix_element.get('color_matrix')
    if not color_matrix:
        return [[1, 1]]
    ncolor = len(color_matrix.get_line_denominators())
    rows = [color_matrix._fixed_Nc_row(i) for i in range(ncolor)]
    for i in range(ncolor):
        for j in range(ncolor):
            if rows[i][j][1]:
                raise NloBornDataError('the Born colour matrix is not real')
            if rows[i][j][0] != rows[j][i][0]:
                raise NloBornDataError('the Born colour matrix is not symmetric')
    return born_support.pack_colour_matrix(lambda i, j: rows[i][j][0], ncolor)


def spin_legs(process):
    """The 1-based legs of the massless vector bosons of a process."""

    model = process.get('model')
    legs = []
    for number, leg in enumerate(process.get_legs_with_decays(), 1):
        particle = model.get_particle(leg.get('id'))
        if particle.get('spin') == 3 and particle.get('mass').lower() == 'zero':
            legs.append(number)
    return legs


def diagram_amplitude_orders(matrix_element):
    """The amplitude order (the index in get_split_orders_mapping) of each
    diagram, 0 for all of them when the amplitudes are not split."""

    diagrams = matrix_element.get('diagrams')
    _, amp_orders = matrix_element.get_split_orders_mapping()
    if not amp_orders:
        return [0] * len(diagrams)
    order_of_amp = {}
    for index, (_, numbers) in enumerate(amp_orders):
        for number in numbers:
            order_of_amp[number] = index
    orders = []
    for diagram in diagrams:
        found = set(order_of_amp[amp.get('number')] for amp in diagram.get('amplitudes'))
        if len(found) != 1:
            raise NloBornDataError('diagram %d has no single amplitude order'
                                   % diagram.get('number'))
        orders.append(found.pop())
    return orders


def fingerprint(born, links, matrices, legs, diagram_orders):
    """A digest of everything NloBornData.h holds."""

    payload = json.dumps(dict(born=born, links=links, link_matrices=matrices,
                              spin_legs=legs, diagram_orders=diagram_orders),
                         sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def born_data(fks_matrix_element):
    """Everything the NLO Born library of an FKS matrix element is made of:
    dict(header=NloBornData.h, fingerprint, born, links, link_matrices,
    spin_legs, diagram_orders). NloBornDataError if the Born cannot have
    the NLO Born outputs."""

    born = fks_matrix_element.born_me
    links = [list(link['link']) for link in fks_matrix_element.color_links]
    matrices = born_support.colour_link_matrices(fks_matrix_element)
    if matrices is None:
        raise NloBornDataError('a colour link of the Born is not real')
    data = dict(born=born_matrix(born), links=links, link_matrices=matrices,
                spin_legs=spin_legs(born.get('processes')[0]),
                diagram_orders=diagram_amplitude_orders(born))
    data['fingerprint'] = fingerprint(data['born'], links, data['link_matrices'],
                                      data['spin_legs'], data['diagram_orders'])
    data['header'] = header_text(data['born'], links, data['link_matrices'],
                                 data['spin_legs'], data['diagram_orders'])
    return data


def counterterm_data(matrix_element):
    """born_data of an extra counterterm of an FKS matrix element (its
    extra_cnt_me_list, born_cnt_<k>.f): the Born and its spin-correlated
    forms, without colour links, which the FKS subtraction does not ask of
    it (extra_cnt)."""

    data = dict(born=born_matrix(matrix_element), links=[], link_matrices=[],
                spin_legs=spin_legs(matrix_element.get('processes')[0]),
                diagram_orders=diagram_amplitude_orders(matrix_element))
    data['fingerprint'] = fingerprint(data['born'], [], [], data['spin_legs'],
                                      data['diagram_orders'])
    data['header'] = header_text(data['born'], [], [], data['spin_legs'],
                                 data['diagram_orders'])
    return data


def header_text(born, links, matrices, legs, diagram_orders):
    """NloBornData.h."""

    npairs = len(born)
    if any(len(matrix) != npairs for matrix in matrices) or len(links) != len(matrices):
        raise NloBornDataError('the link matrices do not match the Born colour basis')

    def array(values):
        return '{ %s }' % ', '.join(str(value) for value in values)

    def rows(values, width, fill):
        if not values:
            return '{ %s }' % array([fill] * width)
        return '{\n    %s }' % ',\n    '.join(array(row) for row in values)

    lines = [
        '// The NLO Born data of this library, written by madmatrix/nlo_born.py:',
        '// see backend/common/NloBorn.h.',
        '#pragma once',
        '',
        'namespace NloBornData',
        '{',
        '  // The colour pairs i <= j of the colour basis',
        '  constexpr int npairs = %d;' % npairs,
        '  // The Born colour matrix, packed as the Fortran CF of born.f (the pairs i <= j,',
        '  // j fastest, the off-diagonal entries doubled), entry p bornNumerator[p] / bornDenominator[p]',
        '  constexpr long long bornNumerator[npairs] = %s;' % array(n for n, _ in born),
        '  constexpr long long bornDenominator[npairs] = %s;' % array(d for _, d in born),
        '  // The colour links (m, n), 1-based legs, and their matrices, packed the same way',
        '  constexpr int nlinks = %d;' % len(links),
        '  constexpr int links[%d][2] = %s;' % (max(1, len(links)), rows(links, 2, 0)),
        '  constexpr long long linkNumerator[%d][npairs] = %s;'
        % (max(1, len(links)), rows([[n for n, _ in m] for m in matrices], npairs, 0)),
        '  constexpr long long linkDenominator[%d][npairs] = %s;'
        % (max(1, len(links)), rows([[d for _, d in m] for m in matrices], npairs, 1)),
        '  // The legs with a spin-correlated Born (the massless vector bosons), 1-based',
        '  constexpr int nspinlegs = %d;' % len(legs),
        '  constexpr int spinLegs[%d] = %s;' % (max(1, len(legs)), array(legs or [0])),
        '  // The amplitude order of each diagram',
        '  constexpr int ndiagramorders = %d;' % len(diagram_orders),
        '  constexpr int diagramAmplitudeOrder[%d] = %s;'
        % (max(1, len(diagram_orders)), array(diagram_orders or [0])),
        '  // The digest of all of the above, which the Born manifest repeats',
        '  constexpr char colorBasisFingerprint[] = "%s";'
        % fingerprint(born, links, matrices, legs, diagram_orders),
        '}',
    ]
    return '\n'.join(lines) + '\n'
