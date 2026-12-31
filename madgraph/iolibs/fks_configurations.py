################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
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
"""The FKS configurations, coupling orders, color flows and Sudakov amplitudes of
a Born with its real emissions, for codes outside the Fortran of an NLO output:
fks_configurations.json, from which MadSpace builds its FKS phase-space mappings
and integrands (madgraph/mg7/nlo). export_fks.py writes the same data for the
Fortran, as fks_info.inc and orders.inc."""

import json

import madgraph.core.helas_objects as helas_objects
import madgraph.fks.fks_common as fks_common
from madgraph import MadGraph5Error


def write_json(filename, fksborn, orders=None):
    """Writes get_fks_configurations to a file."""
    with open(filename, 'w') as stream:
        json.dump(get_fks_configurations(fksborn, orders), stream, indent=1)


def get_fks_configurations(fksborn, orders=None):
    """The FKS configurations of a Born, as in fks_info.inc, for codes outside
    the Fortran (MadSpace builds its FKS phase-space mappings from them):

        nincoming: number of incoming particles
        born_pdgs: PDG codes of the Born, in the order of its momenta
        configurations[]: one per FKS configuration, in the order of
            fks_info.inc (nFKSprocess = position + 1):
            i_fks, j_fks: positions of i and of the emitter j in the real
                process, 1-based as in fks_info.inc
            ij_pdg: PDG code of the parton i + j of the Born, at the position
                of j (j - 1 if i < j)
            real_pdgs: PDG codes of the real process, in the order of its
                momenta
            real_me: the real matrix element, 1-based (matrix_<real_me>.f)
            need_color_links, need_charge_links: whether the configuration
                has a soft singularity (QCD, QED)
            splitting_type: the coupling orders of the splitting
            extra_cnt_index: the extra counterterm, -1 for none
            real_colors: colour representation of each particle of the real
                process (1, 3, -3, 8), PARTICLE_TYPE_D of fks_info.inc
            real_charges: electric charge of each particle of the real
                process, PARTICLE_CHARGE_D
            real_tags: whether each particle of the real process is tagged
                (!a! for an identified photon), PARTICLE_TAG_D
            fks_j_from_i: for each particle i of the real process (position
                i - 1), the particles j with which it forms an FKS pair, all
                1-based, FKS_J_FROM_I_D: the pairs whose sector functions
                partition the phase space of the real process
        born_flavors: the flavours that share the Born matrix element, the
            PDG codes of each in the order of its momenta, as the processes of
            the Born (the first is born_pdgs)
        real_flavors[]: those of each real matrix element (real_me =
            position + 1), whose luminosity parton_lum_<real_me>.f sums over
            them in this order (the first is real_pdgs of its configurations)
        extra_counterterms[]: the Borns of the extra counterterms
            (born_cnt_<n>.f, n = position + 1), which configurations with a
            second splitting type use for it (extra_cnt_index), for a pair of
            a quark and its antiquark that comes from a gluon or a photon:
            born_pdgs: PDG codes of the Born of the other mother, in the order
                of the Born (cnt_pdg of extra_cnt_wrapper.f)

        orders (with the coupling orders of get_split_orders_info):
            split_orders: names of the split orders, as ordernames of
                orders.inc
            born: the coupling combinations of the Born, the powers of each
                split order in the squared matrix element, in the order of
                its split-order contributions
            nlo: those of the NLO contributions, as amp_split_orders.inc after
                the Born ones
            max_born, max_nlo: the maximal power of each split order at the
                Born and at NLO, born_orders and nlo_orders of orders.inc
                (1000 for no limit)
            extra_born: for each extra counterterm, the coupling combinations
                of its Born, in the order of its split-order contributions
                (SQSPLITORDERS of born_cnt_<n>.f)

        ewsudakov (with --ewsudakov, see get_ewsudakov_info): the matrix
            elements of the Sudakov approximation of the EW corrections

        born_color_flows (see get_born_color_flows): the colour flows of the
            Born and whether each is leading, as MC@NLO picks them

    The Born is the real process without i, with i + j at the position of j.
    A Born without FKS configurations ([LOonly]) has none, not the fake one
    of fks_info.inc.

    With merged flavours (nlo_flavor_grouping) the entries of the Born and of
    its configurations are in flavor_classes, see get_flavor_classes."""
    born_legs = fksborn.born_me['processes'][0]['legs']
    configurations = []
    info_list = fksborn.get_fks_info_list()
    for info in info_list:
        fks_info = info['fks_info']
        real = fksborn.real_processes[info['n_me'] - 1]
        flavor_class = info.get('flavor_class')
        nexternal = len(info['pdgs'])
        fks_j_from_i = [[] for _ in range(nexternal)]
        if not real.isfinite:
            for i, js in physical_fks_j_from_i(real, info).items():
                fks_j_from_i[i - 1] = list(js)
        ij_pdg = fks_info['ij_id']
        if flavor_class:
            ij_pdg = flavor_class['born_pdgs'][
                min(fks_info['i'], fks_info['j']) - 1]
        configurations.append({
            'i_fks': fks_info['i'],
            'j_fks': fks_info['j'],
            'ij_pdg': ij_pdg,
            'real_pdgs': list(info['pdgs']),
            'real_me': info['n_me'],
            'need_color_links': fks_info['need_color_links'],
            'need_charge_links': fks_info['need_charge_links'],
            'splitting_type': list(fks_info['splitting_type']),
            'extra_cnt_index': fks_info['extra_cnt_index'],
            'real_colors': list(flavor_class['real_colors'] if flavor_class
                                else real.colors),
            'real_charges': list(flavor_class['real_charges'] if flavor_class
                                 else real.charges),
            'real_tags': [bool(tag) for tag in real.particle_tags],
            'fks_j_from_i': fks_j_from_i,
        })

    def flavors(matrix_element):
        return [[leg['id'] for leg in process['legs']]
                for process in matrix_element['processes']]

    extra_cnt_me_list = getattr(fksborn, 'extra_cnt_me_list', [])
    data = {
        'nincoming': len([leg for leg in born_legs if not leg['state']]),
        'born_pdgs': [leg['id'] for leg in born_legs],
        'born_flavors': flavors(fksborn.born_me),
        'real_flavors': [flavors(real.matrix_element)
                         for real in fksborn.real_processes],
        'configurations': configurations,
        'extra_counterterms': [
            {'born_pdgs': [leg['id'] for leg in me['processes'][0]['legs']]}
            for me in extra_cnt_me_list],
    }
    if orders is not None:
        names = orders['split_orders']
        born_count = orders['amp_split_size_born']
        data['orders'] = {
            'split_orders': list(names),
            'born': [list(o) for o in orders['amp_split_orders'][:born_count]],
            'nlo': [list(o) for o in orders['amp_split_orders'][born_count:]],
            'max_born': [orders['max_born_orders'].get(o, 1000) for o in names],
            'max_nlo': [orders['max_nlo_orders'].get(o, 1000) for o in names],
            'extra_born': [
                [list(o) for o in me.get_split_orders_mapping()[0]]
                for me in extra_cnt_me_list],
        }
    if any('flavor_class' in info for info in info_list):
        if getattr(fksborn, 'ewsudakov', False):
            raise MadGraph5Error('The Sudakov approximation of the EW '
                                 'corrections has no merged flavours')
        for name in ('born_pdgs', 'born_flavors', 'real_flavors',
                     'configurations', 'extra_counterterms'):
            del data[name]
        data['flavor_classes'] = get_flavor_classes(
            fksborn, info_list, configurations, data.get('orders'))
        return data
    if getattr(fksborn, 'ewsudakov', False):
        data['ewsudakov'] = get_ewsudakov_info(fksborn)
    if isinstance(fksborn.born_me, helas_objects.HelasMatrixElement):
        data['born_color_flows'] = get_born_color_flows(fksborn.born_me)
    return data


def physical_fks_j_from_i(real, info):
    """The FKS pairs of a real process at a configuration of
    get_fks_info_list, with merged flavours those of the physical ones, for the
    versions of MadGraph that find them."""
    if 'flavor_class' in info and hasattr(fks_common, 'physical_fks_j_from_i'):
        return fks_common.physical_fks_j_from_i(real, info)
    return real.fks_j_from_i


def get_flavor_classes(fksborn, info_list, configurations, orders):
    """The physical flavours of a Born with merged ones: one entry per class of
    Born flavours with the same matrix elements (get_fks_flavor_partition of
    fks_helas_objects.py), which is what a subprocess directory without merged
    flavours is, with the entries of get_fks_configurations for that directory:
    born_pdgs, born_flavors, real_flavors, configurations, extra_counterterms,
    orders (with the extra_born of its extra counterterms) and born_color_flows.
    The numbers real_me and extra_cnt_index count the matrix elements of the
    class. It also has what locates them in the directory:

        configurations[].index: the configuration of fks_info.inc, 1-based
        born_diagrams: the numbers of the diagrams of the Born that contribute
        born_propagators: for those that are Born configurations the PDG code
            of each propagator, SPROP or TPRID of born_conf.inc (by the number
            of its line, -1, -2, ...), which has the codes of merged particles.
            Only from the versions of MadGraph that find them.
        real_matrix_elements[]: per real matrix element of the class
            matrix_element: that of the directory, 1-based
                (matrix_<matrix_element>.f)
            diagrams: the numbers of its diagrams that contribute"""
    classes = {}
    for k, info in enumerate(info_list):
        entry = info['flavor_class']
        # the configurations of a class of the Born all start with its first
        # flavour
        classes.setdefault(entry['born_flavor_index'], []).append(k)
    result = []
    for _, members in sorted(classes.items()):
        first = info_list[members[0]]['flavor_class']
        born_flavors = {}
        reals = {}
        extras = []
        data = {'born_pdgs': list(first['born_pdgs'])}
        entries = []
        for k in members:
            info = info_list[k]
            entry = info['flavor_class']
            rows = entry.get('class_rows') or [entry]
            for row in rows:
                born_flavors[row.get('born_row_position', 1)] = list(
                    row['born_pdgs'])
            key = (info['n_me'], tuple(row['real_flavor_index'] for row in rows))
            if key not in reals:
                real_me = fksborn.real_processes[info['n_me'] - 1].matrix_element
                reals[key] = {
                    'number': len(reals) + 1,
                    'flavors': [list(row['real_pdgs']) for row in rows],
                    'matrix_element': info['n_me'],
                    'diagrams': flavor_diagrams(real_me, entry['real_flavor']),
                }
            configuration = dict(configurations[k], index=k + 1,
                                 real_me=reals[key]['number'])
            extra = configuration['extra_cnt_index']
            if extra >= 0:
                extra = (extra, tuple(entry['extra_cnt_pdgs']))
                if extra not in extras:
                    extras.append(extra)
                configuration['extra_cnt_index'] = extras.index(extra)
            entries.append(configuration)
        data['born_flavors'] = [
            born_flavors[position] for position in sorted(born_flavors)]
        data['real_flavors'] = [real['flavors'] for real in reals.values()]
        data['configurations'] = entries
        data['extra_counterterms'] = [
            {'born_pdgs': list(pdgs)} for _, pdgs in extras]
        data['born_diagrams'] = flavor_diagrams(
            fksborn.born_me, first['born_flavor'])
        propagators = born_propagators(fksborn.born_me, first['born_flavor'])
        if propagators is not None:
            data['born_propagators'] = propagators
        data['real_matrix_elements'] = [
            {name: real[name] for name in ('matrix_element', 'diagrams')}
            for real in reals.values()]
        if orders is not None:
            data['orders'] = dict(orders, extra_born=[
                orders['extra_born'][extra] for extra, _ in extras])
        data['born_color_flows'] = get_born_color_flows(
            fksborn.born_me, data['born_diagrams'])
        result.append(data)
    return result


def born_propagators(born_me, flavor):
    """The PDG codes of the propagators of the Born configurations for a
    flavour (see get_flavor_classes), None if the exporter does not give them."""
    from madgraph.iolibs.export_fks import ProcessExporterFortranFKS as exporter
    if not hasattr(exporter, 'get_row_propagator_ids'):
        return None
    configurations = exporter.get_configurations(born_me)
    rows = exporter.get_row_propagator_ids(born_me, configurations, flavor)
    return {born_me.get('diagrams')[index].get('number'): ids
            for (index, _, _), ids in zip(configurations, rows)
            if ids is not None}


def flavor_diagrams(matrix_element, flavor):
    """The numbers of the diagrams of a matrix element with merged flavours
    that contribute for a flavour (get_external_flavor)."""
    diagrams = [diagram.get('number') for diagram
                in matrix_element.get('diagrams') if diagram.has_flavor(flavor)]
    if not diagrams:
        raise MadGraph5Error('No diagram of %s for the flavour %s' % (
            matrix_element.get('processes')[0].nice_string(), list(flavor)))
    return diagrams


def get_born_color_flows(born_me, contributing=None):
    """The colour flows of a Born matrix element as MC@NLO takes them, in the
    order of the colour flows (and of jamp2) of the Born:

        flows: per colour flow the colour and anticolour of each Born leg,
            in the order of its momenta, ICOLUP of born_leshouche.inc
        leading: whether each colour flow is leading, that is whether a Born
            configuration (a diagram of born_conf.inc) contributes to it at
            leading colour, ICOLAMP of born_coloramps.inc for any
            configuration, as set_QCD_flows of montecarlocounter.f takes it

    With merged flavours contributing are the numbers of the diagrams of a
    flavour, whose leading flows are given.
    A Born without colour has one flow without colours."""
    process = born_me['processes'][0]
    legs = process.get_legs_with_decays()
    nexternal, ninitial = born_me.get_nexternal_ninitial()
    if not born_me.get('color_basis'):
        return {'flows': [[[0, 0]] * nexternal], 'leading': [True]}
    model = process.get('model')
    representations = {
        leg.get('number'): model.get_particle(leg.get('id')).get_color()
        * (-1) ** (1 + leg.get('state'))
        for leg in legs}
    flows = [
        [list(flow[leg.get('number')]) for leg in legs]
        for flow in born_me.get('color_basis').color_flow_decomposition(
            representations, ninitial)]
    # the leading flows of each diagram, as get_icolamp_lines of export_v4
    basis = born_me.get('color_basis').get_flow_basis()
    max_nc = max(v[4] - v[5] for value in basis.values() for v in value)
    diagram_flows = {}
    for flow, element in enumerate(sorted(basis.keys())):
        for diagram in basis[element]:
            if diagram[4] - diagram[5] == max_nc:
                diagram_flows.setdefault(diagram[0] + 1, set()).add(flow)
    # the configurations of born_conf.inc: the diagrams with the fewest legs
    # at their largest vertex, as write_born_conf_file
    largest = {}
    for index, diagram in enumerate(born_me.get('base_amplitude').get('diagrams')):
        number = born_me.get('diagrams')[index].get('number')
        if contributing is None or number in contributing:
            largest[number] = max(len(vertex.get('legs'))
                                  for vertex in diagram.get('vertices'))
    minvert = min(largest.values())
    leading = set()
    for number, size in largest.items():
        if size == minvert:
            leading |= diagram_flows.get(number, set())
    return {'flows': flows,
            'leading': [flow in leading for flow in range(len(flows))]}


def get_ewsudakov_lo(fksborn):
    """Whether the Born of an FKS matrix element generated with --ewsudakov
    has a LO1 and a LO2, as ewsudakov_haslo.inc: the LO1 is the only
    coupling combination of the Born within its orders (born_sq_orders), the
    LO2 the one with two powers of QCD less and two of QED more. Returns
    has_lo1, has_lo2, their positions in amp_split (1-based, -100 for none)
    and their coupling combinations (None for none).
    Raises MadGraph5Error for a Born with more than one coupling combination
    within its orders."""
    squared_orders_born, amp_orders = fksborn.born_me.get_split_orders_mapping()
    split_orders = fksborn.born_me['processes'][0]['split_orders']
    born_orders = [fksborn.born_me['processes'][0]['born_sq_orders'][ordd]
                   for ordd in split_orders]

    # check that there is at most one coupling combination
    # that satisfies the born_orders constraints
    # (this is a limitation of the current implementation of the EW sudakov
    nborn = 0
    for orders in squared_orders_born:
        if all([orders[i] <= born_orders[i] for i in range(len(born_orders))]):
            nborn += 1

    if nborn > 1:
        raise MadGraph5Error("ERROR: Sudakov approximation does not support cases where" + \
                " the Born has more than one coupling combination, found %d)" % nborn)

    # now we can see if the process has a LO1
    has_lo1 = bool(nborn)
    if has_lo1:
        lo1_pos = squared_orders_born.index(tuple(born_orders)) + 1
    else:
        lo1_pos = -100

    # now determine the LO2 orders
    lo2_orders = list(born_orders)
    lo2_orders[split_orders.index('QCD')] += -2
    lo2_orders[split_orders.index('QED')] += 2

    has_lo2 = tuple(lo2_orders) in squared_orders_born

    if has_lo2:
        lo2_pos = squared_orders_born.index(tuple(lo2_orders)) + 1
    else:
        lo2_pos = -100

    return {'has_lo1': has_lo1, 'has_lo2': has_lo2,
            'lo1_pos': lo1_pos, 'lo2_pos': lo2_pos,
            'lo1': born_orders if has_lo1 else None,
            'lo2': lo2_orders if has_lo2 else None}


def get_ewsudakov_info(fksborn):
    """The matrix elements of the Sudakov approximation of the EW corrections
    to the Born of an FKS matrix element generated with --ewsudakov, as
    ewsudakov_wrapper.f calls them:

        scheme: the scheme of the parameter renormalisation, 'gmu' for a
            model with Gmu in its name, 'alpha_mz' otherwise (numder_*.f)
        has_lo1, has_lo2, lo1, lo2: the LO1 and the LO2 of the Born, see
            get_ewsudakov_lo, lo1 and lo2 their coupling combinations (null
            for none)
        helicities: the helicities of the Born, NHEL of ewsudakov_wrapper.f
        goldstone[]: the matrix elements with Goldstone bosons in place of
            longitudinal W and Z bosons (ewsudakov_goldstone_me_<n>.f, n =
            position + 1). A helicity of the Born takes the first one whose
            legs all have helicity 0, the Born where none has.
            legs: the replaced particles, 1-based positions in the Born
            pdgs: PDG codes of its process
        interference[]: the interferences of the base amplitude with one with
            particles replaced by isospin partners (ewsudakov_me_<n>.f, n =
            position + 1)
            type: cew (Z and photon, the LSC and C terms), iz1 (one Higgs
                and neutral Goldstone), iz2 (two of them), ipm2 (two
                particles with their charge changed, the SSC terms)
            base: the base amplitude, 0 for the Born, n for goldstone[n - 1]
            legs: the replaced particles, 1-based positions in the Born
            old_pdgs, new_pdgs: their PDG codes before and after
            pdgs: PDG codes of its process"""
    born_me = fksborn.born_me
    lo = get_ewsudakov_lo(fksborn)
    model = born_me['processes'][0]['model']
    sudakov = fksborn.sudakov_matrix_elements
    goldstone = [me for me in sudakov if me['type'] == 'goldstone']
    others = [me for me in sudakov if me['type'] != 'goldstone']

    def pdgs(me):
        return [leg['id'] for leg in me['matrix_element']['processes'][0]['legs']]

    # write_sudakov_me pads the PDG codes of the replaced particles with zeros
    def replaced(me, k):
        return list(me['pdgs'][k][:len(me['legs'])])

    return {
        'scheme': 'gmu' if 'Gmu' in model.get('name') else 'alpha_mz',
        'has_lo1': lo['has_lo1'],
        'has_lo2': lo['has_lo2'],
        'lo1': lo['lo1'],
        'lo2': lo['lo2'],
        'helicities': [list(hel) for hel in born_me.get_helicity_matrix()],
        'goldstone': [{'legs': [leg['number'] for leg in me['legs']],
                       'pdgs': pdgs(me)} for me in goldstone],
        'interference': [{'type': me['type'],
                          'base': me['base_amp'],
                          'legs': [leg['number'] for leg in me['legs']],
                          'old_pdgs': replaced(me, 0),
                          'new_pdgs': replaced(me, 1),
                          'pdgs': pdgs(me)} for me in others],
    }


def get_split_orders_info(matrix_element):
    """The coupling orders of an FKS matrix element, as orders.inc and
    amp_split_orders.inc write them: the split orders (their names), the
    maximal powers of each at the Born and at NLO, the positions of QCD and
    QED among them (1-based, -1 if absent) and the coupling combinations
    (powers of each split order) of the amp_split arrays, the Born ones
    first."""
    born_orders = {}
    for ordd, val in matrix_element.born_me['processes'][0]['born_sq_orders'].items():
        born_orders[ordd] = val 

    nlo_orders = {}
    for ordd, val in matrix_element.born_me['processes'][0]['squared_orders'].items():
        nlo_orders[ordd] = val

    split_orders = \
            matrix_element.born_me['processes'][0]['split_orders']

    pert_orders = \
            matrix_element.born_me['processes'][0]['perturbation_couplings']

    max_born_orders = {}
    max_nlo_orders = {}

    model = matrix_element.born_me['processes'][0]['model']

    # first get the max_born_orders
    if list(born_orders.keys()) == ['WEIGHTED']:
        # if user has not specified born_orders, check the 'weighted' for each
        # of the split_orders contributions
        wgt_ord_max = born_orders['WEIGHTED']
        squared_orders, amp_orders = matrix_element.born_me.get_split_orders_mapping()
        for sq_order in squared_orders:
            # put the numbers in sq_order in a dictionary, with as keys
            # the corresponding order name
            ord_dict = {}
            assert len(sq_order) == len(split_orders) 
            for o, v in zip(split_orders, list(sq_order)):
                ord_dict[o] = v

            wgt = sum([v * model.get('order_hierarchy')[o] for \
                    o, v in ord_dict.items()])
            if wgt > wgt_ord_max:
                continue

            for o, v in ord_dict.items():
                try:
                    max_born_orders[o] = max(max_born_orders[o], v)
                except KeyError:
                    max_born_orders[o] = v

    else:
        for o in [oo for oo in split_orders if oo != 'WEIGHTED']:
            try:
                max_born_orders[o] = born_orders[o]
            except KeyError:
                # if the order is not in born_orders set it to 1000
                max_born_orders[o] = 1000
            try:
                max_nlo_orders[o] = nlo_orders[o]
            except KeyError:
                # if the order is not in born_orders set it to 1000
                max_nlo_orders[o] = 1000

    # keep track also of the position of QED, QCD in the order array
    # might be useful in the fortran code
    qcd_pos = -1
    qed_pos = -1
    if 'QCD' in split_orders:
        qcd_pos = split_orders.index('QCD') + 1
    if 'QED' in split_orders:
        qed_pos = split_orders.index('QED') + 1

    # determine the size of the array that keeps track
    # of the different split orders, and the position 
    # of the different split order combinations in this array
    # to be written in orders_to_amp_split_pos.inc and
    #                  amp_split_pos_to_orders.inc

    # the number of squared orders of the born ME
    amp_split_orders = []
    squared_orders, amp_orders = matrix_element.born_me.get_split_orders_mapping()
    amp_split_size_born =  len(squared_orders)
    amp_split_orders += squared_orders

    #then check the real emissions
    for realme in matrix_element.real_processes:
        squared_orders, amp_orders = realme.matrix_element.get_split_orders_mapping()
        for order in squared_orders:
            if not order in amp_split_orders:
                amp_split_orders.append(order)

    # check also the virtual 
    #  may be needed for processes without real emissions, e.g. z > v v 
    #  Note that for a loop_matrix_element squared_orders has a different format
    #  (see the description of the get_split_orders_mapping function in loop_helas_objects)
    try:
        squared_orders, amp_orders = matrix_element.virt_matrix_element.get_split_orders_mapping()
        squared_orders = [so[0] for so in squared_orders]
        for order in squared_orders:
            if not order in amp_split_orders:
                amp_split_orders.append(order)
    except AttributeError:
        pass

    # special treatment needed for the case when the sudakov
    # matrix elements are generated. This can be either the case
    # of LOonly=SDK (no virtual/reals, only sudakov)
    # or of [QCD SDK] virtual and reals, but of QCD origin.
    # In both case a coupling combination corresponding to 
    # born_orders + 2*QED must be added
    if  matrix_element.ewsudakov:
        # compute the born orders
        born_orders = []
        split_orders = matrix_element.born_me['processes'][0]['split_orders'] 
        for ordd in split_orders:
            born_orders.append(matrix_element.born_me['processes'][0]['born_sq_orders'][ordd])
        # increase the QED order
        born_orders[split_orders.index('QED')] += 2
        if tuple(born_orders) not in amp_split_orders:
            amp_split_orders.append(tuple(born_orders))

    amp_split_size=len(amp_split_orders)

    return {
        'split_orders': list(split_orders),
        'max_born_orders': max_born_orders,
        'max_nlo_orders': max_nlo_orders,
        'qcd_pos': qcd_pos,
        'qed_pos': qed_pos,
        'amp_split_orders': [list(o) for o in amp_split_orders],
        'amp_split_size_born': amp_split_size_born,
    }
