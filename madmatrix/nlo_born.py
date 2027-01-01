"""The data of an NLO Born library (backend/common/NloBorn.h).

An NLO Born library is the MadMatrix library of the Born of an FKS process
directory. On top of what an LO library returns, it gives the colour-correlated
Born, the helicity-flip interferences of its massless vector bosons, the square
of every amplitude order at every helicity row, the colour-flow weights and the
colour amplitudes (the UMAMI 1.6 draft keys, see
dev/notes/nlo_madmatrix_born_phase3c.md). The colour algebra is done in C++
from NloBornData.h, which this module writes:

- the Born colour matrix and the matrix of <T_m . T_n> for every pair m < n of
  coloured legs (UMAMI_OUT_COLOR_CORRELATED), packed as the Fortran CF of
  born.f: the colour pairs i <= j, j running fastest, each off-diagonal entry
  doubled (it stands for (i, j) and (j, i)), as exact fractions. The matrix of a
  pair is that of the colour link of MadFKS (fks_common.legs_to_color_link_string),
  which is <T_m . T_n> with every leg taken as outgoing;
- the colour representation of every leg (UMAMI_META_COLOR_REPRESENTATIONS);
- the legs that have a helicity-flip interference: the massless vector bosons,
  the only mothers whose spin correlation the FKS subtraction uses
  (sborncol_fsr and sborncol_isr in fks_singular.f);
- the amplitude order of each diagram, so that a caller can restore the
  coupling powers of the diagram weights of a library evaluated at unit
  couplings;
- a fingerprint of all of it, which the Born manifest repeats: the bridge checks
  the two against each other (UMAMI_META_COLOR_BASIS) when it loads the library.
"""

from __future__ import absolute_import

import hashlib
import json

from madgraph import MadMatrixRefusal
from madgraph.fks import fks_common
from madgraph.iolibs import born_support


class NloBornDataError(MadMatrixRefusal):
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


def leg_colours(process):
    """The signed colour representation of each leg of a process, as
    UMAMI_META_COLOR_REPRESENTATIONS: 1 for a leg without colour."""

    model = process.get('model')
    return [model.get_particle(leg.get('id')).get_color()
            for leg in process.get_legs_with_decays()]


def colour_pairs(colours):
    """The 1-based legs (m, n), m < n, of every pair of coloured legs, in the
    order of UMAMI_OUT_COLOR_CORRELATED: (1, 2), (1, 3), ..., (1, n_c),
    (2, 3), ... over the coloured legs."""

    legs = [number for number, colour in enumerate(colours, 1) if colour != 1]
    return [[m, n] for k, m in enumerate(legs) for n in legs[k + 1:]]


def colour_correlation_matrices(matrix_element, pairs):
    """The packed matrix of <T_m . T_n>, every leg taken as outgoing, of each
    pair (m, n), m != n, of legs of a HELAS matrix element: the colour link of
    MadFKS. None if one of them is not real."""

    process = matrix_element.get('processes')[0]
    basis = matrix_element.get('color_basis')
    ncolor = max(1, len(basis))
    legs = fks_common.to_fks_legs(process.get_legs_with_decays(), process.get('model'))
    matrices = []
    for m, n in pairs:
        for leg in (legs[m - 1], legs[n - 1]):
            if abs(leg.get('color')) not in born_support.CASIMIRS:
                raise NloBornDataError('no colour correlation of a leg in the colour '
                                       'representation %d' % leg.get('color'))
        insertion = fks_common.legs_to_color_link_string(legs[m - 1], legs[n - 1],
                                                         pert='QCD')
        matrix = fks_common.born_color_insertion(basis, insertion)
        if any(imaginary for _, imaginary in matrix.values()):
            return None
        matrices.append(born_support.pack_colour_matrix(
            lambda i, j: matrix[i, j][0], ncolor))
    return matrices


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


def fingerprint(data):
    """A digest of everything NloBornData.h holds."""

    payload = json.dumps(dict(born=data['born'], colors=data['colors'],
                              color_correlated=data['color_correlated'],
                              color_pairs=data['color_pairs'],
                              correlation_matrices=data['correlation_matrices'],
                              spin_legs=data['spin_legs'],
                              diagram_orders=data['diagram_orders']),
                         sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def library_data(matrix_element, correlated):
    """Everything the NLO Born library of a HELAS matrix element is made of:
    dict(header=NloBornData.h, fingerprint, born, colors, color_correlated,
    color_pairs, correlation_matrices, spin_legs, diagram_orders), with the
    colour correlations only if correlated."""

    process = matrix_element.get('processes')[0]
    colours = leg_colours(process)
    pairs = colour_pairs(colours) if correlated else []
    matrices = colour_correlation_matrices(matrix_element, pairs)
    if matrices is None:
        raise NloBornDataError('a colour correlation of the Born is not real')
    data = dict(born=born_matrix(matrix_element), colors=colours,
                color_correlated=correlated, color_pairs=pairs,
                correlation_matrices=matrices, spin_legs=spin_legs(process),
                diagram_orders=diagram_amplitude_orders(matrix_element))
    data['fingerprint'] = fingerprint(data)
    data['header'] = header_text(data)
    return data


def born_data(fks_matrix_element):
    """library_data of the Born of an FKS matrix element, with its colour
    correlations. NloBornDataError if the Born cannot have the NLO Born
    outputs."""

    return library_data(fks_matrix_element.born_me, correlated=True)


def counterterm_data(matrix_element):
    """library_data of an extra counterterm of an FKS matrix element (its
    extra_cnt_me_list, born_cnt_<k>.f): the Born and its helicity-flip
    interferences, without colour correlations, which the FKS subtraction
    does not ask of it (extra_cnt)."""

    return library_data(matrix_element, correlated=False)


def header_text(data):
    """NloBornData.h."""

    born, colours, pairs = data['born'], data['colors'], data['color_pairs']
    matrices, legs = data['correlation_matrices'], data['spin_legs']
    diagram_orders = data['diagram_orders']
    npairs = len(born)
    if any(len(matrix) != npairs for matrix in matrices) or len(pairs) != len(matrices):
        raise NloBornDataError('the colour-correlation matrices do not match the '
                               'Born colour basis')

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
        '  // The signed colour representation of each leg (UMAMI_META_COLOR_REPRESENTATIONS)',
        '  constexpr int nlegs = %d;' % len(colours),
        '  constexpr int colors[%d] = %s;' % (max(1, len(colours)), array(colours or [1])),
        '  // Whether the library returns UMAMI_OUT_COLOR_CORRELATED; its pairs of coloured',
        '  // legs (m, n), m < n, 1-based, in its order, and the matrices of <T_m . T_n>,',
        '  // packed the same way',
        '  constexpr bool colorCorrelated = %s;' % ('true' if data['color_correlated'] else 'false'),
        '  constexpr int nlinks = %d;' % len(pairs),
        '  constexpr int links[%d][2] = %s;' % (max(1, len(pairs)), rows(pairs, 2, 0)),
        '  constexpr long long linkNumerator[%d][npairs] = %s;'
        % (max(1, len(pairs)), rows([[n for n, _ in m] for m in matrices], npairs, 0)),
        '  constexpr long long linkDenominator[%d][npairs] = %s;'
        % (max(1, len(pairs)), rows([[d for _, d in m] for m in matrices], npairs, 1)),
        '  // The legs with a helicity-flip interference (the massless vector bosons), 1-based',
        '  constexpr int nspinlegs = %d;' % len(legs),
        '  constexpr int spinLegs[%d] = %s;' % (max(1, len(legs)), array(legs or [0])),
        '  // The amplitude order of each diagram',
        '  constexpr int ndiagramorders = %d;' % len(diagram_orders),
        '  constexpr int diagramAmplitudeOrder[%d] = %s;'
        % (max(1, len(diagram_orders)), array(diagram_orders or [0])),
        '  // The digest of all of the above, which the Born manifest repeats',
        '  constexpr char colorBasisFingerprint[] = "%s";' % data['fingerprint'],
        '}',
    ]
    return '\n'.join(lines) + '\n'
