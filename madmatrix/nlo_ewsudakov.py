"""The EW Sudakov amplitudes of an NLO Born library (backend/common/EWSudakov.h).

With --ewsudakov, the Born of an FKS process directory comes with the amplitudes
of the Sudakov approximation of its EW corrections (madgraph/fks/sudakov.py):

- the Goldstone amplitudes: the Born with some of its longitudinal W and Z bosons
  replaced by their Goldstone bosons. The base amplitude of a helicity row is the
  first of them whose replaced legs all have helicity 0 in that row, or the Born;
- the partner amplitudes: a base amplitude with one or two legs replaced by an
  SU(2) partner, which interfere with it.

Each is a process of its own, written in EWSudakov/<name>/ of the directory of the
Born and compiled into its library as one unit (backend/common/EWSudakovUnit.cc).
This module writes EWSudakovData.h, what the library needs to combine them: the
replaced legs, the colour matrices between the bases of two amplitudes, the pairs
of amplitude orders that make the LO1 and the LO2, and the masses that the momenta
are reshuffled to.
"""

from __future__ import absolute_import

import fractions

from madgraph import MadMatrixRefusal
from madgraph.iolibs.export_ewsud_density import (
    colour_matrix, sudakov_gmu_scheme, sudakov_lo_orders)

# The terms of the partner amplitudes, as UMAMI_META_EW_SUDAKOV_INTERFERENCES
# numbers them
PARTNER_TYPES = ('cew', 'iz1', 'iz2', 'ipm2')


# The parameters that the parameter renormalisation shifts, with their component
# in the direction of the derivative (ewsudakov_direction of
# Template/NLO/SubProcesses/ewsudakov_madmatrix.f). Component 1 is G_F or 1/alpha,
# by the scheme of the model (shifted_parameters)
SHIFTED_PARAMETERS = (('mdl_MZ', 2), ('mdl_MW', 3), ('mdl_MT', 4), ('mdl_ymt', 4),
                      ('mdl_MH', 5), ('mdl_ntadpole', 6))


class NloEwSudakovError(MadMatrixRefusal):
    """The EW Sudakov amplitudes cannot be evaluated by MadMatrix."""


def amplitudes(fks_matrix_element):
    """(bases, partners): the amplitudes in the order of the C++ tables, as
    dict(name, matrix_element, legs), a partner also with its type, base (the
    index in bases) and pdgs. bases[0] is the Born, which has no unit."""

    entries = fks_matrix_element.sudakov_matrix_elements

    def legs(entry):
        return [leg['number'] for leg in entry['legs'] if leg.get('number')]

    bases = [dict(name=None, matrix_element=fks_matrix_element.born_me, legs=[])]
    index = {0: 0}  # base_amp counts the entries from 1, 0 is the Born
    for number, entry in enumerate(entries, 1):
        if entry['type'] == 'goldstone':
            index[number] = len(bases)
            bases.append(dict(name='base%d' % len(bases), legs=legs(entry),
                              matrix_element=entry['matrix_element']))
    partners = []
    for entry in entries:
        if entry['type'] == 'goldstone':
            continue
        if entry['type'] not in PARTNER_TYPES:
            raise NloEwSudakovError('unknown EW Sudakov term %s' % entry['type'])
        partners.append(dict(
            name='partner%d' % (len(partners) + 1), legs=legs(entry),
            matrix_element=entry['matrix_element'], type=entry['type'],
            base=index[entry['base_amp']], pdgs=[list(pdgs) for pdgs in entry['pdgs']]))
    return bases, partners


def orders_of(matrix_element, names):
    """The amplitude orders of a matrix element, as powers of the couplings names."""

    split_orders = matrix_element.get('processes')[0].get('split_orders')
    if sorted(split_orders) != sorted(names):
        raise NloEwSudakovError('the EW Sudakov amplitudes have other coupling orders '
                                'than the Born')
    _, amp_orders = matrix_element.get_split_orders_mapping()
    return [tuple(powers[split_orders.index(name)] for name in names)
            for powers, _ in amp_orders]


def order_pairs(left, right, target):
    """The pairs (m, n) of amplitude orders of two amplitudes whose product has the
    squared order target, none without a target."""

    if target is None:
        return []
    return [(m, n) for m, a in enumerate(left) for n, b in enumerate(right)
            if tuple(x + y for x, y in zip(a, b)) == tuple(target)]


def real_colour_matrix(cache, base, other):
    """The colour matrix [i][j] between the colour bases of two amplitudes, base
    being the conjugate one, in fractions."""

    basis1, basis2 = base.get('color_basis'), other.get('color_basis')
    if not basis1 or not basis2:
        if basis1 or basis2:
            raise NloEwSudakovError('only one of two EW Sudakov amplitudes has colour')
        return [[1]]
    matrix = colour_matrix(cache, basis1, basis2)
    rows = [matrix._fixed_Nc_row(i) for i in range(len(basis1))]
    if any(entry[1] for row in rows for entry in row):
        raise NloEwSudakovError('a colour matrix of the EW Sudakov amplitudes is not real')
    return [[entry[0] for entry in row] for row in rows]


def reshuffling(partner, model):
    """[(leg, old mass, new mass)] of the legs of a partner amplitude that take
    another mass, the masses as names of the model; empty if none does. Two final
    legs move together (EWSudakovReshuffling.h): both are there if one changes."""

    legs = [(leg, model.get_particle(old).get('mass'), model.get_particle(new).get('mass'))
            for leg, old, new in zip(partner['legs'], *partner['pdgs'])]
    changed = [(leg, old, new) for leg, old, new in legs if old != new]
    if changed and len(legs) == 2 and min(partner['legs']) > 2:
        return legs
    return changed


def shifted_parameters(model):
    """[(name, component)] of the parameters that the direction of the derivative
    moves. In the complex-mass scheme the top Yukawa is no input: it follows the
    mass, whose derivative has its part."""

    first = 'mdl_Gf' if sudakov_gmu_scheme(model) else 'aEWM1'
    inputs = [parameter.name for parameter in model.get('parameters')[('external',)]]
    return [(name, component) for name, component in ((first, 1),) + SHIFTED_PARAMETERS
            if name != 'mdl_ymt' or name in inputs]


def ewsudakov_data(fks_matrix_element, mass_name=None):
    """dict(header=EWSudakovData.h, bases, partners) of an FKS matrix element.
    mass_name maps the name of a mass of the model to the member of the C++
    Parameters. NloEwSudakovError if MadMatrix cannot evaluate them."""

    mass_name = mass_name or (lambda name: 'ZERO' if name.lower() == 'zero' else name)
    born = fks_matrix_element.born_me
    process = born.get('processes')[0]
    model = process.get('model')
    if len([leg for leg in process.get('legs') if not leg.get('state')]) != 2:
        raise NloEwSudakovError('the EW Sudakov approximation is that of a 2 > n process')
    names = list(process.get('split_orders'))
    lo1, lo2 = sudakov_lo_orders(born)
    bases, partners = amplitudes(fks_matrix_element)
    cache = {}

    colours, pairs = [], []  # the entries of all colour matrices, of all order pairs

    def table(entries, values):
        """The position of values in entries, where equal ones are shared"""
        for start in range(len(entries) - len(values) + 1):
            if entries[start:start + len(values)] == values:
                return start
        entries.extend(values)
        return len(entries) - len(values)

    for base in bases:
        me = base['matrix_element']
        base['orders'] = orders_of(me, names)
        matrix = real_colour_matrix(cache, me, me)
        base['ncolor'] = len(matrix)
        base['colour'] = table(colours, [entry for row in matrix for entry in row])
        base['pairs'] = []
        for target in (lo1, lo2):
            found = order_pairs(base['orders'], base['orders'], target)
            base['pairs'].append((table(pairs, found), len(found)))
    moves = [[]]  # the distinct reshufflings, the first one leaves the momenta alone
    for partner in partners:
        me, base = partner['matrix_element'], bases[partner['base']]
        orders = orders_of(me, names)
        matrix = real_colour_matrix(cache, base['matrix_element'], me)
        partner['ncolor'], partner['norders'] = len(matrix[0]), len(orders)
        partner['colour'] = table(colours, [entry for row in matrix for entry in row])
        found = order_pairs(orders, base['orders'], lo1)
        partner['pairs'] = (table(pairs, found), len(found))
        move = [(leg, mass_name(old), mass_name(new))
                for leg, old, new in reshuffling(partner, model)]
        if move not in moves:
            moves.append(move)
        partner['move'] = moves.index(move)
    qed = names.index('QED')
    powers = [orders[qed] if orders else 0 for orders in (lo1, lo2)]
    return dict(bases=bases, partners=partners, lo1=lo1, lo2=lo2,
                parameters=shifted_parameters(model),
                header=header_text(bases, partners, moves, colours, pairs, powers))


def units(data):
    """The amplitudes of an ewsudakov_data that are units of the library, in the
    order they are written; none for None."""

    return [entry for entry in data['bases'] + data['partners'] if entry['name']] if data else []


def manifest_entry(data):
    """What the manifest of the Born library says of its EW Sudakov amplitudes: the
    interferences in the order of UMAMI_META_EW_SUDAKOV_INTERFERENCES."""

    return {
        'bases': [{'legs': base['legs'], 'process': process_string(base)}
                  for base in data['bases']],
        'interferences': [
            {'type': partner['type'], 'base': partner['base'], 'legs': partner['legs'],
             'old_pdgs': partner['pdgs'][0], 'new_pdgs': partner['pdgs'][1],
             'process': process_string(partner)} for partner in data['partners']],
        'parameters': data['parameters'], 'lo1': data['lo1'], 'lo2': data['lo2']}


def process_string(entry):
    return entry['matrix_element'].get('processes')[0].nice_string(
        prefix=False, print_weighted=False)


def header_text(bases, partners, moves, colours, pairs, powers):
    """EWSudakovData.h: its types are those of backend/common/EWSudakovTables.h."""

    def braces(values):
        return '{ %s }' % ', '.join(str(value) for value in values)

    def two(values, fill):
        return braces(list(values) + [fill] * (2 - len(values)))

    def array(ctype, name, entries, empty='{}'):
        """An array with one entry a line, never of size zero (a compiler
        extension): a single empty one stands for none."""
        entries = entries or [empty]
        return ['    constexpr %s %s[%d] = {' % (ctype, name, len(entries)),
                ',\n'.join('      ' + entry for entry in entries) + ' };']

    def factory(entry):
        return 'makeEWSudakovUnit_%s' % entry['name'] if entry['name'] else 'nullptr'

    def declarations(entries):
        return ['  std::unique_ptr<EWSudakovUnit> %s( const std::shared_ptr<Parameters>& );'
                % factory(entry) for entry in entries if entry['name']]

    def masses(names):
        return two(['&Parameters::%s' % name for name in names], 'nullptr')

    base_rows = [braces([
        factory(base), '%du' % sum(1 << (leg - 1) for leg in base['legs']),
        base['ncolor'], len(base['orders']), base['colour'],
        braces(base['pairs'][0]), braces(base['pairs'][1])]) for base in bases]
    move_rows = [braces([
        len(move), two([leg for leg, _, _ in move], 0),
        masses([old for _, old, _ in move]),
        masses([new for _, _, new in move])]) for move in moves]
    partner_rows = [braces([
        factory(partner), PARTNER_TYPES.index(partner['type']) + 1, partner['base'],
        two(partner['legs'], 0), two(partner['pdgs'][1], 0), partner['ncolor'],
        partner['norders'], partner['colour'], partner['move'],
        braces(partner['pairs'])]) for partner in partners]

    lines = [
        '// The EW Sudakov amplitudes of this library, written by madmatrix/nlo_ewsudakov.py:',
        '// see backend/common/EWSudakov.h, and EWSudakovTables.h for the types.',
        '#pragma once',
        '',
        '#include "EWSudakovTables.h"',
        '',
        'namespace madmatrix',
        '{',
        '  // The amplitudes, a unit of the library each (EWSudakovUnit.h)',
        *declarations(bases),
        '#ifndef MADMATRIX_DUAL',
        *declarations(partners),
        '#endif',
        '',
        '  namespace EWSudakovData',
        '  {',
        '    // The powers of e of the LO1 and of the LO2',
        '    constexpr int qedPowers[2] = %s;' % braces(powers),
        '    // The entries of the colour matrices, by rows: a row for each colour of the',
        '    // base, a column for each colour of the other amplitude',
        '    constexpr double colour[%d] = %s;' % (
            len(colours), braces(colour_entry(value) for value in colours)),
        '    // The pairs of amplitude orders',
        *array('OrderPair', 'orderPairs', [braces(pair) for pair in pairs]),
        '    // The base amplitudes: the Born, then the Goldstone amplitudes:',
        *['    //   %s' % process_string(base) for base in bases],
        '    constexpr int nbase = %d;' % len(bases),
        *array('Base', 'bases', base_rows),
        '#ifndef MADMATRIX_DUAL // DUAL=1 has the base amplitudes only',
        '    // The changes of the external masses, the first one is none',
        '    constexpr int nmove = %d;' % len(moves),
        *array('Move', 'moves', move_rows),
        '    // The partner amplitudes:',
        *['    //   %s' % process_string(partner) for partner in partners],
        '    constexpr int npartner = %d;' % len(partners),
        *array('Partner', 'partners', partner_rows),
        '#endif',
        '  }',
        '}']
    return '\n'.join(lines) + '\n'


def colour_entry(value):
    """A fraction as a constant expression of C++, correctly rounded."""

    value = fractions.Fraction(value)
    if value.denominator == 1:
        return '%d.' % value.numerator
    return '%d. / %d.' % (value.numerator, value.denominator)
