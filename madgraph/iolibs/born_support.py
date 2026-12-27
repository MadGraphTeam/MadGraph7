"""Output-wide Born providers and labelled MC history metadata.

The registry is prepared before forking exporters. Workers only write their own
records; no worker updates a shared manifest. Generated Fortran has private
provider state and passes model state and results explicitly across the DSO API.
Providers share a colour density across soft links, cache complete Born results,
and rescale saved diagrams after a certified strong-coupling change.
"""

import ast
from fractions import Fraction
import inspect
import itertools
import json
import shutil
import logging
import os
from pathlib import Path
import re

from madgraph import MadGraph5Error

logger = logging.getLogger('madgraph.born_support')
from madgraph.core import helas_objects
from madgraph.fks import fks_common


def freeze(value):
    if isinstance(value, dict):
        return tuple((k, freeze(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def evaluator_tag(amplitude):
    """Use HELAS equivalence without merging native process identities.

    The process number controls grouping/event bookkeeping, not the numerical
    HELAS evaluator. Keep it in the context record, but do not compile the
    same implementation again solely because the user chose another number.
    All other HELAS checks, including permutations and symmetry, remain.
    """
    tag = helas_objects.IdentifyMETag.create_tag(amplitude)
    tag[1] = 0
    return tag


def context_record(exporter, me):
    """The HELAS tag of the FKSHelasProcess me and its compatibility
    signature, which prepare compares. (In the low_mem_multicore_nlo_generation
    mode, the process which finalizes the matrix element computes it.)"""
    born = me.born_me
    proc = born['processes'][0]
    tag = evaluator_tag(born['base_amplitude'])
    signature = (
        tuple(t.get_external_numbers() for t in tag[-1]),
        freeze(proc['split_orders']), freeze(proc['born_sq_orders']),
        freeze(proc['squared_orders']),
        me.ewsudakov, sudakov_signature(exporter, me),
        tuple(exporter.get_den_factor_lines(me)),
        tuple(exporter.get_ij_lines(me)),
        freeze([i['fks_info'] for i in me.get_fks_info_list()]),
        freeze([i.get('flavor_class') for i in me.get_fks_info_list()]),
        tuple(evaluator_tag(e['base_amplitude'])
              for e in me.extra_cnt_me_list))
    return (tag, signature)


def sudakov_signature(exporter, me):
    """The EW Sudakov amplitudes that the provider of the FKSHelasProcess me
    serves: those of an mg7 output are in the MadMatrix library of the Born
    (madmatrix/nlo_ewsudakov.py), so directories with other ones (u u~ and
    d d~ have the same Born diagrams, not the same SU(2) partners) cannot
    share it. A Fortran output has them in each P directory."""
    if not exporter.opt.get('nlo_real_offload'):
        return ()
    return tuple(
        (m['type'], m['base_amp'], tuple(leg['number'] for leg in m['legs']),
         evaluator_tag(m['matrix_element']['base_amplitude']))
        for m in me.sudakov_matrix_elements)


def prepare(exporter, records):
    """Assign stable context/provider IDs using the existing HELAS tags.

    Keep native contexts even when their evaluator is shared. A tag alone is
    insufficient: the labelled external order, splitting orders, normalization
    and extra-Born roles are part of the compatibility contract as well.
    records holds the name of the P directory of each matrix element,
    followed by its context_record.
    """
    providers = []
    registry = {}
    for context, (name, tag, signature) in enumerate(sorted(records), 1):
        provider = next((i for i, (t, s, _) in enumerate(providers, 1)
                         if tag == t and signature == s), None)
        if provider is None:
            providers.append((tag, signature, name))
            provider = len(providers)
        registry[name] = dict(context=context, provider=provider,
                              source=providers[provider-1][2])
    exporter.born_support_registry = registry


# The quadratic Casimir C of the colour representations (absolute values of
# get_color) whose colour links MadFKS writes: the link of a massive leg with
# itself is C/2 times the Born (fks_common.legs_to_color_link_string)
CASIMIRS = {3: Fraction(4, 3), 8: Fraction(3)}


def pack_colour_matrix(entry, ncolor):
    """The symmetric colour matrix entry(i, j) (a number or a Fraction) packed
    as the CF of born.f: [[numerator, denominator]] over the colour pairs
    i <= j, j fastest, each off-diagonal entry doubled (it stands for (i, j)
    and (j, i))."""
    packed = []
    for i in range(ncolor):
        for j in range(i, ncolor):
            value = Fraction(entry(i, j)) * (1 if i == j else 2)
            packed.append([value.numerator, value.denominator])
    return packed


def colour_link_matrices(me):
    """The packed matrix of every colour link of the FKS matrix element me
    (me.color_links, in that order), or None if one of them is not real."""
    born = me.born_me
    proc = born['processes'][0]
    ncolor = max(1, len(born['color_basis']))
    legs = fks_common.to_fks_legs(proc.get_legs_with_decays(), proc['model'])
    matrices = []
    for link in me.color_links:
        m, n = link['link']
        insertion = fks_common.legs_to_color_link_string(
            legs[m-1], legs[n-1], pert=me.perturbation)
        matrix = fks_common.born_color_insertion(born['color_basis'], insertion)
        if any(imaginary for _, imaginary in matrix.values()):
            return None
        matrices.append(pack_colour_matrix(lambda i, j: matrix[i, j][0], ncolor))
    return matrices


def worker_record(exporter, me, amp_orders):
    """Write immutable native metadata alongside the worker's generated files."""
    name = Path.cwd().name
    entry = dict(exporter.born_support_registry[name])
    born = me.born_me
    proc = born['processes'][0]
    sq, amps = born.get_split_orders_mapping()
    entry.update(directory=name, nexternal=me.get_nexternal_ninitial()[0],
                 nincoming=born.get_nexternal_ninitial()[1],
                 born_pdgs=[[leg['id'] for leg in process.get_legs_with_decays()]
                            for process in born['processes']],
                 nprocesses=len(born['processes']),
                 ngraphs=born.get_number_of_amplitudes(),
                 ncolor=max(1, len(born['color_basis'])),
                 nhelicity=born.get_helicity_combinations(),
                 namps=len(amps), nsqamps=len(sq),
                 orders=proc['split_orders'], amp_orders=amp_orders,
                 born_orders=sq,
                 links=[link['link'] for link in me.color_links],
                 extra=len(me.extra_cnt_me_list),
                 # the squared orders of each extra counterterm (born_cnt_<k>.f)
                 extra_orders=[[list(o) for o in matrix.get_split_orders_mapping()[0]]
                               for matrix in me.extra_cnt_me_list],
                 frame_map=list(getattr(me, 'user_leg_order', []) or
                                range(1, len(proc.get_legs_with_decays())+1)),
                 born_identity=born['identical_particle_factor'], sectors=[],
                 explicit_buffers=True)
    if exporter.opt.get('nlo_real_offload'):
        # An mg7 output has no Fortran Born, extra counterterm or real: the
        # MadMatrix Born libraries (mc_born_madmatrix) take G and GAL(1) from
        # the model state of each request, the bridge gives the reals the
        # same, and both take every other parameter from the param card.
        # No Fortran evaluator reads the couplings, so there is no helicity
        # matrix to certify (helicity_state_signature).
        entry['born_model_inputs'] = ['g', 'gal']
        entry['helicity_matrices'] = []
        if me.real_processes:
            entry['real_model_inputs'] = ['g', 'gal']
    else:
        entry['helicity_matrices'] = [
            helicity_matrix_metadata(matrix, proc['model'])
            for matrix in [born]+list(me.extra_cnt_me_list)+
            [real.matrix_element for real in me.real_processes]]
    # The real density is only applicable to real symmetric links (None
    # otherwise). The MadMatrix Born library (madmatrix/nlo_born.py) has the
    # same matrices.
    entry['colour_matrices'] = colour_link_matrices(me)
    for sector, info in enumerate(me.get_fks_info_list(), 1):
        real = me.real_processes[info['n_me']-1]
        fks = info['fks_info']
        processes = fks_common.physical_fks_processes(real.matrix_element, info)
        entry['sectors'].append(dict(
            sector=sector, real=info['n_me'], fks=fks,
            processes=[fks_common.external_process_identity(p, real.particle_tags)
                       for p in processes],
            real_identity=(processes[0].identical_particle_factor() if 'flavor_class' in info
                           else real.matrix_element['identical_particle_factor']),
            born_flavor_index=info.get('flavor_class', {}).get('born_flavor_index', 0),
            allowed=sorted((i, j) for i, js in fks_common.physical_fks_j_from_i(
                               real, info).items()
                           for j in js if i > entry['nincoming'] and i != j)))
    entry['physical_fks_classes'] = any('flavor_class' in info for info in me.get_fks_info_list())
    if entry['physical_fks_classes']:
        physical = [fks_common.physical_fks_processes(born, info, 'born')[0]
                    for info in me.get_fks_info_list()]
        entry['sector_born_pdgs'] = [[leg['id'] for leg in p.get_legs_with_decays()]
                                     for p in physical]
        entry['sector_born_identities'] = [p.identical_particle_factor() for p in physical]
        entry['born_pdgs'] = [entry['sector_born_pdgs'][0]]
        entry['born_identity'] = entry['sector_born_identities'][0]
        entry['nprocesses'] = 1
    Path('born_support.json').write_text(json.dumps(entry, indent=2, sort_keys=True)+'\n')


def labelled_maps(native, outer, nincoming, anchors=None):
    """Flavour/tag preserving label maps, with incoming ordering fixed.

    With anchors, enumerate their orientations and choose the first compatible
    spectator map. Exchanging identical spectators adds no history, so the
    registry must not enumerate their factorially many permutations.
    """
    def restrictions(identity):
        # Coupling names describe the same physical restrictions regardless of
        # the order chosen for the numerical split-order arrays.
        constraints, decays = identity
        return (constraints[:6]+(tuple(sorted(constraints[6])),)+constraints[7:], decays)

    native_key, outer_key = native[0], outer[0]
    if isinstance(native_key, tuple) and len(native_key) == 2:
        native_key, outer_key = restrictions(native_key), restrictions(outer_key)
    if native_key != outer_key or len(native[1]) != len(outer[1]):
        return
    ns, os_ = native[1], outer[1]
    if ns[:nincoming] != os_[:nincoming]:
        return
    choices = [[i+1 for i, s in enumerate(os_) if i >= nincoming and s == leg]
               for leg in ns[nincoming:]]
    if anchors is not None:
        moving = sorted({leg for leg in anchors if leg > nincoming})
        for labels in itertools.product(*(choices[leg-nincoming-1] for leg in moving)):
            if len(set(labels)) != len(labels):
                continue
            perm = dict(zip(moving,labels))
            used = set(labels)
            for leg in range(nincoming+1,len(ns)+1):
                if leg in perm:
                    continue
                label = next((i for i in choices[leg-nincoming-1] if i not in used),None)
                if label is None:
                    break
                perm[leg] = label
                used.add(label)
            else:
                yield tuple(range(1,nincoming+1))+tuple(perm[leg] for leg in range(nincoming+1,len(ns)+1))
        return
    for final in itertools.product(*choices):
        if len(set(final)) == len(final):
            yield tuple(range(1, nincoming+1)) + final


def resolve_histories(records, strict=True):
    """Resolve physical real flavours independently of grouped-list ordering.

    A row maps every outer flavour to its native PDF entry (zero means that
    native group does not contain that flavour). Identical spectator exchanges
    are one history; ordered emitter/emitted orientations remain distinct.
    """
    result = {}
    for outer in records:
        sectors = []
        for sector in outer['sectors']:
            op = freeze(sector['processes'])
            rows = {}
            ownership = {}
            ambiguous = []
            for native in records:
                if native['nexternal'] != outer['nexternal']:
                    continue
                if set(native['orders']) != set(outer['orders']):
                    continue
                order_map = [outer['orders'].index(o)+1 for o in native['orders']]
                amplitude_map = []
                for powers in native['amp_orders']:
                    reordered = [powers[native['orders'].index(o)] for o in outer['orders']]
                    amplitude_map.append(next((i for i, p in enumerate(outer['amp_orders'], 1)
                                               if list(p) == reordered), 0))
                for ns in native['sectors']:
                    np = freeze(ns['processes'])
                    fi = ns['fks']
                    for ofl, physical in enumerate(op, 1):
                        candidates = {}
                        for nfl, native_physical in enumerate(np, 1):
                            for perm in labelled_maps(native_physical, physical, outer['nincoming'],
                                                      anchors=(fi['i'],fi['j'])):
                                pair = (perm[fi['i']-1], perm[fi['j']-1])
                                # The lexicographically first spectator map is
                                # deterministic; swapping spectators adds no pole.
                                candidates.setdefault(pair, (nfl, perm))
                        for pair, (nfl, perm) in candidates.items():
                            key = (ofl,) + pair
                            identity = (native['context'], ns['sector'])
                            if key in ownership and ownership[key] != identity:
                                if strict:
                                    raise MadGraph5Error('Ambiguous global MC history %s: %s and %s' %
                                                         (key, ownership[key], identity))
                                ambiguous.append((key, ownership[key], identity))
                            ownership[key] = identity
                            rowkey = identity + (perm,)
                            row = rows.setdefault(rowkey, dict(
                                provider=native['provider'], context=native['context'],
                                sector=ns['sector'], i=pair[0], j=pair[1],
                                permutation=perm, flavours=[0]*len(op),
                                orders=order_map, amplitudes=amplitude_map,
                                splitting=fi['splitting_type'],
                                extra=fi['extra_cnt_index']+1))
                            row['flavours'][ofl-1] = nfl
            missing = [(ifl, i, j) for ifl in range(1, len(op)+1)
                       for i, j in sector['allowed'] if (ifl, i, j) not in ownership]
            sectors.append(dict(sector=sector['sector'],
                                histories=[rows[k] for k in sorted(rows)],
                                unresolved=missing, ambiguous=ambiguous))
        result[outer['directory']] = sectors
    return result


def statements(source):
    """Read generated fixed-form Fortran without changing string literals."""
    pending = ''
    for line in source.expandtabs(8).splitlines():
        if not line.strip() or line[0] in 'cC*!':
            continue
        body = line[6:] if len(line) > 6 else ''
        if len(line) > 5 and line[5] not in ' 0':
            # A long HELAS call can put its closing parenthesis on a new
            # line. Its continuation indentation is not argument padding.
            # Leave quoted calls alone so literal contents stay untouched.
            if (re.match(r'''\s*call\b[^'"]*$''', pending, re.I)
                    and body.lstrip().startswith(')')):
                pending += body.lstrip()
            else:
                pending += ' ' + body
        else:
            if pending:
                yield pending
            pending = (line[:5].strip()+' ' if line[:5].strip() else '')+body
    if pending:
        yield pending


def expand(path, stack=()):
    path = Path(path)
    if path.resolve() in stack:
        raise MadGraph5Error('Recursive Born include: %s' % path)
    result = []
    for statement in statements(path.read_text()):
        match = re.match(r'''\s*include\s*['"]([^'"]+)['"]''', statement, re.I)
        if match:
            result.extend(expand(path.parent / match[1], stack+(path.resolve(),)))
        else:
            result.append(statement)
    return result


def include_dependencies(path, seen=None):
    seen = set() if seen is None else seen
    path = Path(path)
    if path in seen:
        return seen
    seen.add(path)
    for line in statements(path.read_text()):
        match = re.match(r'''\s*include\s*['"]([^'"]+)['"]''', line, re.I)
        if match:
            include_dependencies(path.parent/match[1], seen)
    return seen


def rename(source, names):
    # Split off quoted strings before replacing identifiers. This also preserves
    # diagnostics containing routine names and paths.
    parts = re.split(r'''('(?:[^']|'')*'|"(?:[^"]|"")*")''', source)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r'(?<!%)\b[a-zA-Z][a-zA-Z_0-9]*\b',
                          lambda m: names.get(m[0].lower(), m[0]), parts[i])
    return ''.join(parts)


def write_fortran(path, lines):
    # Generated statements are already valid Fortran. In particular, passing
    # arbitrary model FORMAT strings through FortranWriter's line splitter can
    # loop indefinitely. These files are built with unlimited fixed line length.
    physical = []
    for line in lines:
        label = re.match(r'^\s*(\d+)\s+(.*)', line)
        physical.append(('%5s %s' % (label[1], label[2])) if label else '      '+line)
    Path(path).write_text('\n'.join(physical)+'\n')


def common_members(lines):
    """Model transfer uses named, typed members, never a raw COMMON byte copy."""
    declarations = {}
    commons = []
    for line in lines:
        m = re.match(r'\s*(double precision|double complex|real\*8|complex\*16)'
                     r'(?:\s*,\s*target)?\s*(?:::)?\s+(.+)', line, re.I)
        if m:
            kind = 'complex' if 'complex' in m[1].lower() else 'real'
            for var in re.split(r',\s*(?![^()]*\))', m[2]):
                vm = re.fullmatch(r'\s*(\w+)(?:\((\d+)\))?\s*', var)
                if not vm:
                    raise MadGraph5Error('Unsupported model declaration for Born transfer: '+line)
                declarations[vm[1].lower()] = (kind, int(vm[2] or 1), vm[2] is not None)
        m = re.match(r'\s*common\s*/(\w+)/\s*(.*)', line, re.I)
        if m:
            commons.extend(v.strip().lower() for v in m[2].split(','))
    result = []
    offsets = dict(real=0, complex=0)
    for name in commons:
        if name not in declarations:
            raise MadGraph5Error('Missing typed Born model-state declaration: '+name)
        kind, size, array = declarations[name]
        lo = offsets[kind]+1
        offsets[kind] += size
        index = '%d:%d' % (lo, offsets[kind]) if array else str(lo)
        result.append((name, kind, index))
    return result, offsets


def helicity_coupling_degrees(model):
    """Prove homogeneity in positive G from the actual UFO expressions.

    Declared QCD orders alone are insufficient (legacy HEFT assigns QCD=0
    to its G**2 Higgs coupling). Unknown functions or inhomogeneous sums
    deliberately return None, selecting the full model-state mask key.
    """
    variables = {v.name.lower(): v for group in ('parameters', 'couplings')
                 for values in model[group].values() for v in values}
    externals = model['parameters'].get(('external',), [])
    external = {v.name.lower() for v in externals}
    strong = {v.name.lower() for v in externals
              if str(getattr(v, 'lhablock', '')).lower() == 'sminputs'
              and list(getattr(v, 'lhacode', [])) == [3]}
    cache, visiting = {}, set()

    def variable(name):
        name = name.lower()
        if name in cache:
            return cache[name]
        if name in visiting or name not in variables:
            raise ValueError('Unknown or cyclic model dependency')
        if name in external:
            return Fraction(2 if name in strong else 0)
        visiting.add(name)
        try:
            value = expression(ast.parse(str(variables[name].expr).strip(), mode='eval').body)
            cache[name] = value
            return value
        finally:
            visiting.remove(name)

    def number(node):
        # Numeric literals are ast.Constant nodes; ast.Num, its deprecated
        # alias, no longer exists in Python 3.14, where every coupling then
        # came out of unknown degree and no output certified G scaling.
        return (isinstance(node, ast.Constant) and not isinstance(node.value, bool)
                and isinstance(node.value, (int, float, complex)))

    def expression(node):
        if number(node):
            return Fraction(0)
        if isinstance(node, ast.Name):
            return variable(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == 'cmath' and node.attr == 'pi':
                return Fraction(0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return expression(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = expression(node.left), expression(node.right)
            if isinstance(node.op, ast.Mult):
                return left+right
            if isinstance(node.op, ast.Div):
                return left-right
            if isinstance(node.op, (ast.Add, ast.Sub)) and left == right:
                return left
            if (isinstance(node.op, ast.Pow) and number(node.right)
                    and not isinstance(node.right.value, complex)):
                return left*Fraction(node.right.value)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) and
                isinstance(node.func.value, ast.Name) and node.func.value.id == 'cmath' else '')
            degrees = [expression(arg) for arg in node.args]
            if name == 'sqrt' and len(degrees) == 1:
                return degrees[0]/2
            if name in ('complexconjugate', 'conjugate', 're', 'im', 'abs') and len(degrees) == 1:
                return degrees[0]
            if name in ('complex', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
                        'log', 'exp', 'sec', 'csc', 'cot') and not any(degrees):
                return Fraction(0)
        raise ValueError('Nonhomogeneous or unsupported model expression')

    result = {}
    for values in model['couplings'].values():
        for coupling in values:
            try:
                degree = variable(coupling.name)
                result[coupling.name.lower()] = int(degree) if degree.denominator == 1 else None
            except (ValueError, SyntaxError, AttributeError, TypeError, ZeroDivisionError):
                result[coupling.name.lower()] = None
    try:
        if variable('g') != 1:
            return dict.fromkeys(result)
    except (ValueError, SyntaxError, AttributeError, TypeError):
        return dict.fromkeys(result)
    return result


def coupling_names(value):
    """The scalar model couplings behind one HELAS coupling argument.

    Grouped HELAS matrices return singleton lists and FLV_Coupling mappings.
    A mapping is passed to HELAS as an FLV_COUPLING record whose VAL pointers
    init_flv_couplings binds to these same scalars, one per flavour.
    """
    if isinstance(value, str):
        return [value.lstrip('-').lower()]
    if isinstance(value, (list, tuple)):
        return [name for member in value for name in coupling_names(member)]
    return [name for member in value.get('flavors').values()
            for name in coupling_names(member)]


def couplings_scaling_as_qcd(model):
    """The couplings of model that are g**QCD times a factor free of g, QCD
    the order of every interaction that carries them. The power of g is
    proven from the UFO expressions (helicity_coupling_degrees): declared
    orders alone do not tell it (heft's G**2 Higgs couplings have order HIG
    and no QCD)."""
    degrees = helicity_coupling_degrees(model)
    orders = {}
    for interaction in model['interactions']:
        qcd = interaction['orders'].get('QCD', 0)
        for coupling in interaction['couplings'].values():
            for name in coupling_names(coupling):
                orders.setdefault(name, set()).add(qcd)
    return frozenset(name for name, qcd in orders.items() if qcd == {degrees.get(name)})


def scales_as_qcd(matrix, model, couplings=None):
    """Is every squared order of the tree matrix element g**QCD times its
    value at unit g? The MadMatrix NLO Born, extra-counterterm and real
    libraries are evaluated at unit g and rescaled so (mc_born_madmatrix,
    nlo_real_bridge.cc) unless they take the physical g. True when every
    coupling it uses is in couplings (couplings_scaling_as_qcd of model,
    computed when None), and no form factor, custom propagator, or mass or
    width that depends on alpha_s can bring another power of g."""
    if couplings is None:
        couplings = couplings_scaling_as_qcd(model)
    names = {name for coupling in matrix.get_used_couplings(output='set')
             for name in coupling_names(coupling)}
    if not names <= couplings:
        return False
    used_lorentz = {name for names_, _, _ in matrix.get_used_lorentz() for name in names_}
    if any(getattr(lorentz, 'formfactors', None) for lorentz in model['lorentz']
           if lorentz.name in used_lorentz):
        return False
    strong = {parameter.name.lower() for key, values in model['parameters'].items()
              if key != ('external',) and any(str(d).lower() in ('as', 'g', 'mu_r') for d in key)
              for parameter in values}
    for wavefunction in matrix.get_all_wavefunctions():
        if wavefunction['particle'].get('propagator') not in ('', None, 0):
            return False
        if any(str(wavefunction.get(key)).lower() in strong for key in ('mass', 'width')):
            return False
    return True


def helicity_matrix_metadata(matrix, model):
    """Certify uniform G scaling in each actual squared-order component.

    A flavour-grouped vertex reads one scalar coupling per flavour. It has a
    G degree only when all of them share it; then every flavour row of the
    matrix has the same amplitude degrees, and the proof is the physical one.
    """
    degrees = helicity_coupling_degrees(model)
    names = {name for coupling in matrix.get_used_couplings(output='set')
             for name in coupling_names(coupling)}
    used = {name: degrees.get(name) for name in sorted(names)}
    result = dict(couplings=used, homogeneous=False)
    # Form factors can read model state hidden from the matrix CALL arguments.
    used_lorentz = {name for names, _, _ in matrix.get_used_lorentz() for name in names}
    if any(getattr(lorentz, 'formfactors', None) for lorentz in model['lorentz']
           if lorentz.name in used_lorentz) or any(v is None for v in used.values()):
        return result
    # P0 is the built-in massless/Feynman-gauge propagator.
    if any(wavefunction['particle'].get('propagator') not in ('', None, 0)
           for wavefunction in getattr(matrix, 'get_all_wavefunctions', lambda: [])()):
        return result
    cache = {}

    def node_degree(node):
        if id(node) not in cache:
            local = {degrees.get(name) for c in node['coupling'] for name in coupling_names(c)}
            if not node['mothers']:
                value = 0
            elif node['interaction_id'] in (0, -1):
                value = sum(node_degree(mother) for mother in node['mothers'])
            else:
                if len(local) != 1 or None in local:
                    raise ValueError('Mixed powers in a HELAS vertex')
                value = local.pop()+sum(node_degree(mother) for mother in node['mothers'])
            cache[id(node)] = value
        return cache[id(node)]

    try:
        amplitudes = {amp['number']: node_degree(amp) for amp in matrix.get_all_amplitudes()}
        _, groups = matrix.get_split_orders_mapping()
        if not groups:
            groups = [((), tuple(amplitudes))]
        orders = {}
        for order, indices in groups:
            powers = {amplitudes[i] for i in indices}
            if len(powers) != 1:
                return result
            orders[order] = powers.pop()
        squared = {}
        for a, da in orders.items():
            for b, db in orders.items():
                key = tuple(x+y for x, y in zip(a, b))
                if key in squared and squared[key] != da+db:
                    return result
                squared[key] = da+db
    except (ValueError, KeyError):
        return result
    result['homogeneous'] = True
    result['amplitude_degrees'] = [amplitudes[i] for i in sorted(amplitudes)]
    return result


def model_object_records(root):
    """The FLV_COUPLING records of Source/MODEL's MODEL_OBJECT module.

    ALOHA_OBJECT uses MODEL_OBJECT for the flavour-coupling record types
    (COUPPTR, FLV_COUPLING), and a flavour-grouped output declares one
    FLV_COUPLING record per FLV_Coupling mapping there. Return the names of
    those records (empty when the module only defines types), or None.

    Nothing in the module gives a record a value: init_flv_couplings binds
    its VAL pointers to the scalar couplings of the mapping, which the
    coupling graph lists (see coupling_names), and fills the constant
    PARTNER tables. A HELAS routine that receives a record as an argument
    therefore reads those couplings only. Any other module variable,
    initializer, attribute, procedure or unknown line returns None, which
    keeps the full model-state key.
    """
    path = root/'Source'/'MODEL'/'flavor_couplings.f'
    if not path.exists():
        return None
    try:
        lines = expand(path)
    except (OSError, MadGraph5Error):
        return None
    member = re.compile(r'\s*(?:double\s+(?:precision|complex)|complex\*(?:16|32)|'
                        r'integer|logical|type\s*\(\s*\w+\s*\))'
                        r'\s*(?:,\s*pointer\s*)?::\s*\w+(?:\([0-9,:+\- ]*\))?\s*')
    variables = re.compile(r'\s*type\s*\(\s*flv_coupling\s*\)\s*::\s*(\w+(?:\s*,\s*\w+)*)\s*')
    found, module, record, records = False, False, None, set()
    for line in lines:
        line = line.split('!', 1)[0].lower()
        if not module:
            if re.fullmatch(r'\s*module\s+model_object\s*', line):
                if found:
                    return None
                found = module = True
            continue
        if record is None:
            match = re.fullmatch(r'\s*type\s+(\w+)\s*', line)
            declared = variables.fullmatch(line)
            if match:
                record = match[1]
            elif declared:
                records.update(name.strip() for name in declared[1].split(','))
            elif re.fullmatch(r'\s*end\s*module(?:\s+model_object)?\s*', line):
                module = False
            elif line.strip():
                return None
        elif re.fullmatch(r'\s*end\s*type(?:\s+'+record+r')?\s*', line):
            record = None
        elif not (line.strip() in ('', 'sequence') or member.fullmatch(line)):
            return None
    if not found or module or record is not None:
        return None
    return frozenset(records)


def model_object_holds_only_types(root):
    """True when Source/MODEL's MODEL_OBJECT module defines derived types only."""
    return model_object_records(root) == frozenset()


def explicit_helas_dependencies(root):
    """Conservatively certify argument-only fixed-form HELAS helpers.

    A homogeneous coupling graph does not constrain a custom helper's module,
    COMMON, or external-function inputs. Reject those instead of assuming
    they share the generated ALOHA routines' dependency contract. Calls may
    only reach another inspected DHELAS routine or a numerical intrinsic.
    Unknown formats/declarations also retain the full model-state key.

    A flavour-grouped vertex receives an FLV_COUPLING record (see
    model_object_records). A helper may declare one as an argument and read
    it, but never re-associate or assign it, nor name a MODEL_OBJECT record:
    it then reads the couplings of the record it is given, as a scalar
    helper reads the coupling it is given.
    """
    directory = root/'Source'/'DHELAS'
    sources = sorted(path for path in directory.iterdir()
                     if path.suffix.lower() in ('.f', '.f90', '.f95', '.for')) if directory.exists() else []
    routines, names = [], set()
    flavour_records = model_object_records(root)
    records = r'(?:mp_)?(?:aloha|aloha2d)' + ('|flv_coupling' if flavour_records is not None else '')
    declaration = re.compile(r'\s*(?:double\s+(?:precision|complex)|'
                             r'(?:real|complex|integer|logical)(?:\*\d+)?|'
                             r'type\s*\(\s*(?:' + records + r')\s*\))'
                             r'\s*(?:::)?\s+(.+)', re.I)
    prepared, aloha_records = [], set()
    start = re.compile(r'\s*(?:[\w*]+\s+)*?(?:subroutine|function)\s+(\w+)', re.I)
    for path in sources:
        if path.suffix != '.f':
            return False
        if any(line.lstrip().startswith('#') for line in path.read_text().splitlines()):
            return False
        try:
            lines = expand(path)
        except (OSError, MadGraph5Error):
            return False
        clean, module, record, contained = [], False, None, False
        for line in lines:
            # String literals and diagnostics cannot declare dependencies.
            line = re.sub(r'''('(?:[^']|'')*'|"(?:[^"]|"")*")''', '', line).split('!', 1)[0].lower()
            if re.match(r'\s*module\s+aloha_object\s*$', line):
                if module:
                    return False
                module = True
                continue
            if contained:
                # Module procedures (the flavour-coupling accessors) are not
                # certified routines: their names stay out of `names`, so a
                # helper calling one is rejected below as any unknown call.
                if re.fullmatch(r'\s*end\s*module(?:\s+aloha_object)?\s*', line):
                    module = contained = False
                continue
            if module and record is None and line.strip() == 'contains':
                contained = True
                continue
            if module:
                # The built-in module carries record definitions only. No
                # module variables, initializers, pointers or procedures may
                # smuggle model inputs past the argument dependency proof.
                # Outputs with MadLoop virtuals install aloha_functions_loop.f,
                # which also defines the quadruple-precision records
                # MP_ALOHA/MP_ALOHA2D (complex*32 members).
                match = re.fullmatch(r'\s*type\s+((?:mp_)?(?:aloha|aloha2d))\s*', line)
                if (record is None and re.fullmatch(r'\s*use\s+model_object\s*', line)
                        and flavour_records is not None):
                    # Flavour-coupling record types and records: see
                    # model_object_records.
                    pass
                elif match and record is None:
                    record = match[1]
                    aloha_records.add(record)
                elif re.fullmatch(r'\s*end\s*type(?:\s+'+str(record)+r')?\s*', line) and record:
                    record = None
                elif re.fullmatch(r'\s*end\s*module(?:\s+aloha_object)?\s*', line) and record is None:
                    module = False
                elif record and (line.strip() == 'sequence' or re.fullmatch(
                        r'\s*(?:double\s+(?:precision|complex)|complex\*32|integer)\s*::\s*'
                        r'\w+(?:\([0-9,:+\- ]+\))?\s*', line)):
                    pass
                elif line.strip():
                    return False
                continue
            clean.append(line)
        if module or record:
            return False
        prepared.append(clean)
    for lines in prepared:
        current = []
        for line in lines:
            if re.fullmatch(r'\s*use\s+aloha_object\s*', line) and 'aloha' in aloha_records:
                continue
            if re.fullmatch(r'\s*use\s+model_object\s*', line) and flavour_records is not None:
                continue
            # USE ALOHA_OBJECT also makes the MODEL_OBJECT records visible.
            if flavour_records and flavour_records & set(re.findall(r'\b\w+\b', line)):
                return False
            if re.search(r'\b(common|use|module|external|save|data|entry|equivalence|procedure)\b', line):
                return False
            if ('::' in line and not declaration.match(line)) or re.search(r'\b(read|open|inquire|include)\b', line):
                return False
            match = start.match(line)
            if match:
                if current:
                    routines.append(current)
                current = [line]
                if match[1] in names:
                    return False
                names.add(match[1])
            else:
                current.append(line)
        if current:
            routines.append(current)
    intrinsics = set('abs acos aimag aint anint asin atan atan2 cmplx conjg cos '
                     'cosh dabs dacos dasin datan datan2 dble dcmplx dconjg dcos '
                     'dcosh ddim dexp dim dimag dint dlog dlog10 dmax1 dmin1 dmod '
                     'dnint dsign dsin dsinh dsqrt dtan dtanh exp int log log10 '
                     'max max0 max1 min min0 min1 mod nint real sign sin sinh '
                     'sqrt tan tanh'.split())
    syntax = {'if', 'elseif', 'while', 'parameter', 'dimension', 'write', 'format'}
    flavour_argument = re.compile(r'\s*type\s*\(\s*flv_coupling\s*\)\s*(?:::)?\s+(.+)')
    for lines in routines:
        arrays, flavour = set(), set()
        for line in lines:
            if start.match(line):
                continue
            decl = declaration.match(line)
            dimension = re.match(r'\s*dimension\s+(.+)', line)
            if decl or dimension:
                body = (decl or dimension)[1]
                if '/' in body or '=' in body:
                    return False
                arrays.update(re.findall(r'\b(\w+)\s*\(', body))
            argument = flavour_argument.fullmatch(line)
            if argument:
                flavour.update(re.findall(r'\b(\w+)\b', re.sub(r'\([^)]*\)', '', argument[1])))
        for line in lines:
            if start.match(line) or declaration.match(line) or re.match(r'\s*dimension\b', line):
                continue
            if flavour:
                # A record is read only: its VAL pointers stay bound to the
                # couplings of its mapping, which are the graph's inputs.
                if '=>' in line:
                    return False
                statement = line
                condition = re.match(r'\s*if\s*\(', statement)
                if condition:
                    # The target of a logical IF follows its condition.
                    depth, end = 1, condition.end()
                    while depth and end < len(statement):
                        depth += {'(': 1, ')': -1}.get(statement[end], 0)
                        end += 1
                    statement = statement[end:]
                assignment = re.split(r'(?<![=/<>])=(?!=)', statement, 1)
                if len(assignment) == 2 and flavour & set(re.findall(r'\b\w+\b', assignment[0])):
                    return False
            if any(name not in names for name in re.findall(r'\bcall\s+(\w+)', line)):
                return False
            # Components of a verified ALOHA record are argument/local data,
            # not external functions or module state.
            expressions = re.sub(r'%\s*\w+\s*\(', '%aloha_component(', line) if aloha_records else line
            references = set(re.findall(r'\b(\w+)\s*\(', expressions))
            if aloha_records:
                references.discard('aloha_component')
            if references - names - arrays - intrinsics - syntax:
                return False
    return True


def helicity_state_signature(root, records, model, members, fixed_members=()):
    """Certify tree inputs for masks, exact amplitude keys and G rescaling."""
    matrices = [matrix for record in records for matrix in record.get('helicity_matrices', [])]
    if not matrices or not all(matrix['homogeneous'] for matrix in matrices):
        return None
    if not explicit_helas_dependencies(root):
        return None
    direct = set()
    # The Born cache's gscale bookkeeping (born.f, SBORN) reads G only to
    # rescale its cached amplitudes by powers of G'/G, i.e. it assumes the
    # very homogeneity certified here; it is not a hidden model input.
    gscale = re.compile(r'\s*(?:rg\s*=\s*g\s*/\s*saved_g|saved_g\s*=\s*g)\s*')
    for record in records:
        source = root/'SubProcesses'/record['directory']
        patterns = ('born.f', 'born_hel.f', 'born_cnt_*.f')
        if 'real_model_inputs' not in record:
            patterns += ('matrix_*.f',)
        for pattern in patterns:
            for path in source.glob(pattern):
                lines = [line.lower() for line in statements(path.read_text())]
                direct.update(re.findall(r'\b[a-zA-Z]\w*\b', '\n'.join(
                    line for line in lines if not gscale.fullmatch(line))))
    independent = {v.name.lower() for v in model['parameters'].get(('external',), [])
                   if not ((str(getattr(v, 'lhablock', '')).lower(),
                            tuple(getattr(v, 'lhacode', []))) in
                           [('sminputs', (3,)), ('loop', (1,))])}
    used = {name: degree for matrix in matrices for name, degree in matrix['couplings'].items()}
    by_name = {name: (kind, index) for name, kind, index in members}
    fixed_names = {name for name, _, _ in fixed_members}
    if 'g' not in by_name or by_name['g'][0] != 'real' or ':' in by_name['g'][1]:
        return None
    signature = dict(g=int(by_name['g'][1]), real=[], complex=[], couplings=[])
    for name in sorted(used):
        if name in fixed_names:
            if used[name] != 0:
                return None
            continue
        if name not in by_name or ':' in by_name[name][1]:
            return None
        kind, index = by_name[name]
        signature['couplings'].append((kind, int(index), used[name]))
    for name, kind, index in members:
        if name in used or name not in direct | independent:
            continue
        # A direct G/mu_R read cannot be discarded just because it normally
        # comes from running couplings; keep it exact as any other input.
        indices = list(map(int, index.split(':')))
        signature[kind].extend(range(indices[0], indices[-1]+1))
    return signature


def write_helicity_state_comparator(path, members, signature):
    """Install an output-specific strong-scaling predicate with exact checks.

    Positive nonzero G and identical normalized couplings imply a nonzero
    common factor per certified squared order. Division roundoff can cause
    harmless relearning; no tolerance can hide a change in a cancellation.
    """
    if signature is None:
        return
    sizes = {kind: max([int(index.split(':')[-1]) for _, k, index in members if k == kind] or [0])
             for kind in ('real', 'complex')}
    lines = ['  logical function born_helicity_state_equal(a,b,model_changed)',
             '    type(BornModelState),intent(in)::a,b',
             '    logical,intent(in),optional::model_changed',
             '    logical::same_model',
             '    real(8)::ga,gb,pa,pb', '    complex(8)::ca,cb',
             '    born_helicity_state_equal=.false.',
             '    if(a%configuration_epoch.ne.b%configuration_epoch)return',
             '    if(.not.allocated(a%real_values).or..not.allocated(b%real_values))return',
             '    if(.not.allocated(a%complex_values).or..not.allocated(b%complex_values))return',
             '    if(size(a%real_values).ne.size(b%real_values))return',
             '    if(size(a%complex_values).ne.size(b%complex_values))return']
    if members:
        lines += ['    if(size(a%%%s_values).ne.%d)return' % (kind, sizes[kind])
                  for kind in ('real', 'complex')]
    lines += [
             '    if(present(model_changed))then',
             '      same_model=.not.model_changed',
             '    else',
             '      same_model=born_model_state_equal(a,b)',
             '    endif',
             '    if(same_model)then',
             '      born_helicity_state_equal=.true.', '      return', '    endif',
             '    ga=a%%real_values(%d)' % signature['g'],
             '    gb=b%%real_values(%d)' % signature['g'],
             '    if(.not.born_is_finite(ga).or..not.born_is_finite(gb))return',
             '    if(ga.le.0d0.or.gb.le.0d0)return']
    for kind in ('real', 'complex'):
        for index in sorted(set(signature[kind])):
            lines.append('    if(a%%%s_values(%d).ne.b%%%s_values(%d))return' % (kind,index,kind,index))
    for kind, index, degree in sorted(signature['couplings']):
        left, right = ('%s%%%s_values(%d)' % (state,kind,index) for state in ('a','b'))
        lines += ['    pa=ga**(%d)' % degree, '    pb=gb**(%d)' % degree,
                  '    if(.not.born_is_finite(pa).or..not.born_is_finite(pb))return',
                  '    if(pa.eq.0d0.or.pb.eq.0d0)return',
                  '    ca=%s/pa' % left, '    cb=%s/pb' % right,
                  '    if(.not.born_is_finite(real(ca,8)).or..not.born_is_finite(aimag(ca)))return',
                  '    if(.not.born_is_finite(real(cb,8)).or..not.born_is_finite(aimag(cb)))return',
                  '    if(real(ca,8).eq.0d0.and.real(%s,8).ne.0d0)return' % left,
                  '    if(real(cb,8).eq.0d0.and.real(%s,8).ne.0d0)return' % right]
        if kind == 'complex':
            lines += ['    if(aimag(ca).eq.0d0.and.aimag(%s).ne.0d0)return' % left,
                      '    if(aimag(cb).eq.0d0.and.aimag(%s).ne.0d0)return' % right]
        lines.append('    if(ca.ne.cb)return')
    lines += ['    born_helicity_state_equal=.true.', '  end function']
    source = path.read_text()
    source = re.sub(r'  logical function born_helicity_state_equal\(a,b(?:,model_changed)?\)[\s\S]*?  end function',
                    '\n'.join(lines), source)
    # Reject the common strong-coupling changes before scanning all other
    # model inputs. Keep the general predicate valid for smaller states.
    fast_check = ('    if(size(a%%real_values).ge.%d)then\n'
                  '      if(a%%real_values(%d).ne.b%%real_values(%d))return\n'
                  '    endif\n' % (signature['g'], signature['g'], signature['g']))
    source = source.replace('    born_model_state_equal=all(',
                            fast_check + '    born_model_state_equal=all(', 1)
    path.write_text(source)


def write_amplitude_state_comparator(path, members, signature):
    """Ignore only certified unused state; compare actual tree inputs exactly.

    The signature's proof excludes hidden HELAS/model dependencies and covers
    every exported tree squared order. Mask homogeneity alone is insufficient
    for SAVEAMP reuse: G, every used coupling (including its phase), and every
    direct/independent input must be identical. Unsupported models retain the
    template's full-state predicate. No rescaling or numerical tolerance is
    applied to an amplitude cache key.
    """
    if signature is None:
        return
    sizes = {kind: max([int(index.split(':')[-1]) for _, k, index in members if k == kind] or [0])
             for kind in ('real', 'complex')}
    indices = {kind: set(signature[kind]) for kind in ('real', 'complex')}
    indices['real'].add(signature['g'])
    for kind, index, _ in signature['couplings']:
        indices[kind].add(index)
    lines = ['  logical function born_amplitude_state_equal(a,b)',
             '    type(BornModelState),intent(in)::a,b',
             '    born_amplitude_state_equal=.false.',
             '    if(a%configuration_epoch.ne.b%configuration_epoch)return',
             '    if(.not.allocated(a%real_values).or..not.allocated(b%real_values))return',
             '    if(.not.allocated(a%complex_values).or..not.allocated(b%complex_values))return']
    for kind in ('real', 'complex'):
        lines += ['    if(size(a%%%s_values).ne.%d.or.size(b%%%s_values).ne.%d)return' %
                  (kind, sizes[kind], kind, sizes[kind])]
        for index in sorted(indices[kind]):
            lines += ['    if(a%%%s_values(%d).ne.b%%%s_values(%d))return' %
                      (kind, index, kind, index)]
    lines += ['    born_amplitude_state_equal=.true.', '  end function']
    source = re.sub(r'  logical function born_amplitude_state_equal\(a,b\)[\s\S]*?  end function',
                    '\n'.join(lines), path.read_text())
    path.write_text(source)


def routine(source, name):
    lines = list(statements(source))
    start = next(i for i, line in enumerate(lines)
                 if re.match(r'\s*(?:[\w*]+\s+)*?(?:subroutine|function)\s+'+name+r'\b', line, re.I))
    end = next(i for i in range(start+1, len(lines)) if lines[i].strip().lower() == 'end')
    return lines[start:end+1]


def without_routine(lines, name):
    result, skipping = [], False
    for line in lines:
        if re.match(r'\s*(?:[\w*]+\s+)*?(?:subroutine|function)\s+'+name+r'\b', line, re.I):
            skipping = True
        if not skipping:
            result.append(line)
        elif line.strip().lower() == 'end':
            skipping = False
    return result


def scalar_provider_lines(lines):
    """Keep the private scalar provider independent of executable lane state.

    Original process files retain their vector entrypoints. The shared Born
    library uses scalar calls and owns its COMMONs, so it must not import the
    executable's DRIVER_VEC or mutable per-lane coupling module.
    """
    result, skipping = [], False
    for line in lines:
        match = re.match(r'(?i)\s*(?:[\w*]+\s+)*?(?:subroutine|function)\s+(\w+)\b', line)
        if match:
            skipping = match[1].lower().endswith('_vec')
        if not skipping:
            result.append(line)
        if line.strip().lower() == 'end':
            skipping = False
    text = '\n'.join(result)
    text = re.sub(r'(?im)^\s*use\s+driver_vec\s*$', '', text)
    text = re.sub(r'(?im)^\s*do\s+i\s*=\s*1\s*,\s*driver_vector_size\s*\n'
                  r'\s*nhel_vec\(:,1:ncomb,i\)\s*=\s*nhel\(:,?:?\)\s*\n\s*enddo\s*$',
                  '', text)
    # The native provider owns the LRU, model key and optional G rescaling.
    # Its restored SAVEAMP must not be overridden by the executable's separate
    # last-result shortcut or last-momentum/coupling check.
    begin = re.search(r'(?im)^\s*if\s*\(calculatedborn\s*\.and\.\s*check_born_amps\)\s*then', text)
    if begin:
        end = re.search(r'(?im)^\s*if\s*\(do_try\(nfksprocess\)\)\s*then', text[begin.end():])
        if end is None:
            raise MadGraph5Error('Unrecognized private Born result-cache block')
        stop = begin.end()+end.start()
        text = text[:begin.start()]+('\nif(calculatedBorn)then\nret_saveamp=saveamp\n'
                                    'else\nsaveamp=(0d0,0d0)\nret_saveamp=(0d0,0d0)\nendif\n')+text[stop:]
    if re.search(r'(?i)\b(?:nhel_vec|driver_vector_size)\b', text):
        raise MadGraph5Error('Unrecognized scalar Born dependency on executable vector state')
    return text.splitlines()


def model_aware_helicity_filter(lines):
    """Relearn each routine's helicity mask when its provider model changes.

    NTRY is per sector for the main Born and scalar for extra counterterms.
    Keeping the epoch local to each routine also handles a counterterm first
    requested several calls after the main Born discovered the new model.
    """
    model_and_frame = [
        'integer born_model_epoch,helicity_model_epoch',
        'common/c_born_model_epoch/born_model_epoch',
        'save helicity_model_epoch', 'data helicity_model_epoch/-1/',
        'integer born_helicity_frame(2),helicity_frame(2)',
        'common/c_born_helicity_frame/born_helicity_frame',
        'save helicity_frame', 'data helicity_frame/2*-1/']
    state_changed = ('helicity_model_epoch.ne.born_model_epoch.or.'
                     'any(helicity_frame.ne.born_helicity_frame)')
    remember_state = ['helicity_model_epoch=born_model_epoch',
                      'helicity_frame=born_helicity_frame']
    dispatch = re.compile(r'(?i)\s*if\s*\(\s*do_try\(nfksprocess\)\s*\)\s*then')
    result, routine_lines = [], []
    for line in lines:
        routine_lines.append(line)
        if line.strip().lower() != 'end':
            continue
        if any(re.match(r'(?i)\s*ntry(?:\([^)]*\))?\s*=\s*ntry', s)
               for s in routine_lines):
            scalar = any(re.match(r'(?i)\s*ntry\s*=\s*ntry', s)
                         for s in routine_lines)
            for statement in routine_lines:
                # Learn individual order components: sums can cancel between
                # different G powers, and extra Borns need every order too.
                if 'goodhel' in statement.lower():
                    statement = re.sub(r'(?i)borns\(([12]),[01]\)\s*\.ne\.\s*0d0',
                        r'maxval(abs(borns(\1,1:nsqampso))).ne.0d0', statement)
                result.append(statement)
                if re.match(r'(?i)\s*implicit\s+none\s*$', statement):
                    result += model_and_frame
                    if scalar:
                        result += ['integer,save::helicity_sector=0']
                if re.match(r'(?i)\s*ntry(?:\([^)]*\))?\s*=\s*ntry', statement):
                    result.pop()
                    changed = state_changed
                    if scalar:
                        changed += '.or.helicity_sector.ne.nfksprocess'
                    result += ['if(%s)then' % changed,
                               'ntry=0', 'goodhel=.false.', *remember_state]
                    if scalar:
                        result += ['helicity_sector=nfksprocess']
                    result += ['endif', statement]
        elif any(dispatch.match(s) for s in routine_lines):
            # The caller disables learning after MAX_TRY in each FKS sector.
            # The learner clears all masks on a new model or helicity frame.
            # Reopen every sector here, including those that had left training.
            for statement in routine_lines:
                if dispatch.match(statement):
                    result += ['if(%s)then' % state_changed, 'do_try=.true.',
                               *remember_state, 'endif']
                result.append(statement)
                if re.match(r'(?i)\s*implicit\s+none\s*$', statement):
                    result += model_and_frame
        else:
            result += routine_lines
        routine_lines = []
    return result + routine_lines


def optimize_real_helicities(lines):
    """Key the helicity filter of the real on the model state.

    Equal squared helicity amplitudes at one momentum are not necessarily
    equal after a boost or at another point: an equality found at one point
    (the T_IDENT shortcut of older templates, removed here if present) can
    change a massive-vector helicity sum under a boost. The template only
    reuses exact mirrors (every helicity negated), and only when every good
    helicity pairs with its mirror (REALMIRROR<N>): that equality is the
    parity of the amplitude, which holds at every point and in every frame.
    The pairing is relearned with the zero-helicity mask.
    """
    indexed = any(re.search(r'(?i)\bntry\s*\(\s*hel_index\s*\)', line) for line in lines)
    state = 'helicity_model_state(hel_index)' if indexed else 'helicity_model_state'
    ntry = 'ntry(hel_index)' if indexed else 'ntry'
    goodhel = 'goodhel(:,hel_index)' if indexed else 'goodhel'
    tident = 't_ident(:,hel_index)'
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r'(?i)\s*if\s*\(\s*ntry(?:\(hel_index\))?\s*\.lt\.\s*2\s*\)\s*then\s*$', line):
            # Replace the entire discovery/reuse conditional by its matrix
            # call. The enclosing GOODHEL predicate and sum remain unchanged.
            depth, end, matrix_call = 1, i+1, None
            while depth and end < len(lines):
                item = lines[end]
                if re.match(r'(?i)\s*call\s+matrix_\w+\s*\(', item):
                    matrix_call = item
                if re.match(r'(?i)\s*if\s*\(.*\)\s*then\s*$', item):
                    depth += 1
                elif re.match(r'(?i)\s*end\s*if\s*$', item):
                    depth -= 1
                end += 1
            if depth or matrix_call is None:
                raise MadGraph5Error('Unrecognized real helicity reuse block')
            result.append(matrix_call)
            i = end
            continue
        if re.match(r'(?i)\s*save\s+t_save\s*,\s*t_ident\s*$', line):
            i += 1
            continue
        line = re.sub(r'(?i),\s*t_ident\(ncomb\)', '', line)
        line = re.sub(r'(?i),\s*t_save\(ncomb,0:nsqampso\)', '', line)
        line = re.sub(r'(?i)^(\s*integer\s+ihel\s*,\s*iden\s*,\s*i)\s*,\s*j\s*$', r'\1', line)
        # MG7 replays the learned helicities once to make the first-point
        # diagram weights follow the same mask as later calls: the good
        # helicities that are not the mirror of an earlier one.
        if re.match(r'(?i)\s*implicit\s+none\s*$', line):
            result += ['use mc_born_types,only:BornModelState,born_helicity_state_equal', line,
                       'type(BornModelState),save::helicity_current_state']
            result += (['type(BornModelState),allocatable,save::helicity_model_state(:)'] if indexed else
                       ['type(BornModelState),save::helicity_model_state'])
        elif re.match(r'(?i)\s*ntry(?:\(hel_index\))?\s*=\s*ntry(?:\(hel_index\))?\s*\+\s*1\s*$', line):
            if indexed:
                result += ['if(.not.allocated(helicity_model_state))allocate(helicity_model_state(hel_configs))']
            result += ['call mc_capture_model_state(helicity_current_state)',
                       'if(.not.born_helicity_state_equal('+state+',helicity_current_state))then',
                       ntry+'=0', goodhel+'=.false.']
            # the mirror pairing is relearned with the mask (the T_IDENT of a
            # legacy template is removed above)
            result += [tident+'=-1'] if indexed else []
            result += [
                       state+'%configuration_epoch=helicity_current_state%configuration_epoch',
                       state+'%real_values=helicity_current_state%real_values',
                       state+'%complex_values=helicity_current_state%complex_values',
                       'endif', line]
        else:
            if 'goodhel' in line.lower():
                line = re.sub(r'(?i)t\(0\)\s*\.ne\.\s*0d0',
                              'maxval(abs(t(1:nsqampso))).ne.0d0', line)
            result.append(line)
        i += 1
    return result


def write_real_helicity_filter(path):
    """Only rewrite the summed routine; retain the generated HELAS source."""
    from madgraph.iolibs.native_histories import write
    source = path.read_text()
    temporary = path.with_suffix('.helicity.tmp')
    def replace(match):
        write(temporary,optimize_real_helicities(list(statements(match[0]))))
        return temporary.read_text().rstrip('\n')
    try:
        source = re.sub(r'^      SUBROUTINE\s+SMATRIX\w+_SPLITORDERS\b[\s\S]*?^      END[ \t]*$',
                        replace,source,flags=re.I|re.M)
        path.write_text(source)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_native_frame_bridge(path, mg7=False):
    """Route frame wrappers through native contexts without changing standalone.

    Each context owns the mapping from FKS-sorted legs to the original user
    order. A frame mask cached for another context must not survive a switch.

    mg7: the output has no Fortran Born (write_wrappers), whose sborn_amp
    facade answers from the provider without per-helicity amplitudes; the
    wrappers that need those, or other Fortran Born routines, stop the run.
    """
    from madgraph.iolibs.native_histories import write
    path = Path(path)
    source = path.read_text()
    if re.search(r'(?i)\bframe_map_active\b', source):
        return
    temporary = path.with_suffix('.frame.tmp')
    if mg7:
        # Frame wrappers of Fortran Born routines that an mg7 output does
        # not have, and that nothing calls: the vector Born of amplitudes_vec,
        # which nothing calls either, and the buffered one-helicity and linked
        # Borns. They stop the run. sborn_amp_saved_frame stays: it is for the
        # EW Sudakov, which needs no per-helicity amplitudes in an mg7 output
        # (ewsudakov_madmatrix.f).
        for name, callee in (('sborn_amp_vec_frame', 'sborn_amp_vec'),
                             ('sborn_onehel_amp_frame', 'sborn_onehel_amp'),
                             ('sborn_sf_amp_frame', 'sborn_sf_amp')):
            body, calls = [], 0
            for line in routine(source, name):
                if re.match(r'(?i)\s*call\s+%s\s*\(' % callee, line):
                    body += ["write(*,*)'%s needs the Fortran Born: use "
                             "--me_exporter=fortran'" % name, 'stop 1']
                    calls += 1
                else:
                    body.append(line)
            if calls != 1:
                raise MadGraph5Error('%s no longer calls %s once' % (name, callee))
            write(temporary, body)
            source, count = re.subn(
                r'^\s{6}subroutine\s+'+name+r'\b[\s\S]*?^\s{6}end\s*$',
                lambda _: temporary.read_text().rstrip('\n'), source, flags=re.I | re.M)
            if count != 1:
                raise MadGraph5Error('Missing frame wrapper: '+name)
    source = re.sub(r'(?i)\bcall\s+(sborn|sborn_sf|extra_cnt)\s*\(',
                    lambda match: 'call '+match[1]+'_native(', source)
    wrappers = ('sborn_frame', 'sborn_onehel_frame', 'sborn_sf_frame',
                'extra_cnt_frame', 'binothlha_frame')
    if mg7:
        # Most of the Born and link requests repeat the point of the request
        # before: its momenta in the frame of me_frame are kept. (The
        # helicity frame below is for the filters of the Fortran Born.)
        kept = ['sborn_frame', 'sborn_sf_frame', 'extra_cnt_frame']
        wrappers = [name for name in wrappers if name not in kept]
        for name in kept:
            body, calls = [], 0
            for line in routine(source, name):
                if re.match(r'(?i)\s*(call\s+get_frame_mask_born\(|integer\s+ids\()', line):
                    continue
                if re.match(r'(?i)\s*double\s+precision\s+p_f\(', line):
                    line += '\n      common/c_mc_born_frame/p_f'
                elif re.match(r'(?i)\s*call\s+boost_to_me_frame\(', line):
                    line = 'call mc_born_frame(p_in)'
                    calls += 1
                body += line.split('\n')
            if calls != 1:
                raise MadGraph5Error('%s no longer calls boost_to_me_frame once' % name)
            write(temporary, body)
            source, count = re.subn(
                r'^\s{6}subroutine\s+'+name+r'\b[\s\S]*?^\s{6}end\s*$',
                lambda _: temporary.read_text().rstrip('\n'), source, flags=re.I | re.M)
            if count != 1:
                raise MadGraph5Error('Missing frame wrapper: '+name)
        write(temporary, [
            'subroutine mc_born_frame(p_in)',
            'use mc_native_context,only:ensure_native_context,native_epoch',
            'implicit none', "include 'nexternal.inc'", "include 'run.inc'",
            'double precision p_in(4*(nexternal-1)),p_f(0:3,nexternal-1)',
            'common/c_mc_born_frame/p_f',
            'double precision,save::p_last(4*(nexternal-1))',
            'integer,save::last_frame=-1,last_epoch=-1',
            'integer ids(nexternal-1),i',
            'call ensure_native_context()',
            # what the mask depends on (get_frame_mask_born)
            'if(frame_id.eq.last_frame.and.native_epoch.eq.last_epoch)then',
            'do i=4*(nexternal-1),1,-1',
            'if(.not.p_in(i).eq.p_last(i))exit',
            'enddo', 'if(i.eq.0)return', 'endif',
            'call get_frame_mask_born(ids)',
            'call boost_to_me_frame(p_in,nexternal-1,ids,p_f)',
            'p_last=p_in', 'last_frame=frame_id', 'last_epoch=native_epoch', 'end'])
        source = source.rstrip('\n')+'\n\n'+temporary.read_text()
    for name in wrappers:
        result = []
        for line in routine(source, name):
            if line.strip().lower() == 'implicit none':
                result += ['use mc_born_types,only:born_active_helicity_frame',
                           'use mc_native_context,only:ensure_native_context,active_context']
            result.append(line)
            if line.strip().lower() == 'implicit none':
                result.append('integer saved_helicity_frame(2),frame_leg')
            if re.match(r'(?i)\s*call\s+get_frame_mask_born\(', line):
                result.insert(len(result)-1, 'call ensure_native_context()')
            if re.match(r'(?i)\s*call\s+(?:sborn_native|sborn_amp|sborn_onehel|sborn_sf_native|extra_cnt_native|binothlha)\(', line):
                result.pop()
                result += ['saved_helicity_frame=born_active_helicity_frame',
                           'if(any(ids.ne.0).and..not.'
                           '(all(ids(1:nincoming).eq.1).and.'
                           'all(ids(nincoming+1:nexternal-1).eq.0)).and..not.'
                           '(all(ids(1:nincoming).eq.0).and.'
                           'all(ids(nincoming+1:nexternal-1).eq.1)))then',
                           # one bit per leg of the frame. Not a loop over ibset:
                           # gfortran 16.2 on arm64 gets it wrong at -O2
                           'born_active_helicity_frame=[active_context,'
                           'sum(merge([(2**frame_leg,frame_leg=1,nexternal-1)],'
                           '0,ids.ne.0))]', 'endif', line,
                           'born_active_helicity_frame=saved_helicity_frame']
        write(temporary, result)
        pattern = r'^\s{6}subroutine\s+'+name+r'\b[\s\S]*?^\s{6}end\s*$'
        source, count = re.subn(pattern, lambda _: temporary.read_text().rstrip('\n'),
                                source, flags=re.I|re.M)
        if count != 1:
            raise MadGraph5Error('Missing native frame wrapper: '+name)
    # The explicit-argument (buffered) path takes its Born from the provider,
    # like the scalar path: the provider also accumulates the helicity-summed
    # colour density from which sborn_sf_store and PickHelicityMC read the
    # colour links and helicity weights. No per-helicity amplitude is
    # returned; sborn_amp_saved_frame still provides them where needed.
    write(temporary, [
        'subroutine sborn_amp_frame(p_in,amp2,jamp2,ret_amp_split,'
        'ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp)',
        'implicit none', "include 'nexternal.inc'", "include 'genps.inc'",
        "include 'orders.inc'", "include 'born_nhel.inc'",
        'double precision p_in(0:3,nexternal-1),ans_summed',
        'double precision amp2(ngraphs),jamp2(0:ncolor)',
        'double precision ret_amp_split(amp_split_size)',
        'double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)',
        'double complex ans_cnt(2,nsplitorders)',
        'double complex ret_saveamp(ngraphs,max_bhel)',
        'double precision provider_amp2(ngraphs),provider_jamp2(0:ncolor)',
        'common/to_amps/provider_amp2,provider_jamp2',
        'double complex provider_ans_cnt(2,nsplitorders)',
        'common/c_born_cnt/provider_ans_cnt',
        'call sborn_frame(p_in,ans_summed)',
        'amp2=provider_amp2', 'jamp2=provider_jamp2',
        'ret_amp_split=amp_split', 'ret_amp_split_cnt=amp_split_cnt',
        'ans_cnt=provider_ans_cnt', 'ret_saveamp=(0d0,0d0)', 'end'])
    pattern = r'^\s{6}subroutine\s+sborn_amp_frame\b[\s\S]*?^\s{6}end\s*$'
    source, count = re.subn(pattern, lambda _: temporary.read_text().rstrip('\n'),
                            source, flags=re.I|re.M)
    if count != 1:
        raise MadGraph5Error('Missing native frame wrapper: sborn_amp_frame')
    for name, real in (('get_frame_mask_born', False), ('get_frame_mask_real', True)):
        result = []
        for line in routine(source, name):
            lower = line.strip().lower()
            if lower == 'implicit none':
                result.append('use mc_native_context,only:native_epoch'+
                              ('' if real else ',native_metadata'))
            if lower == ('integer cached_id_r' if real else 'integer cached_id'):
                result += ['integer cached_epoch', 'save cached_epoch',
                           'data cached_epoch/-1/']
                if not real:
                    result.append('integer frame_map_active(nexternal-1)')
            if re.match(r'(?i)\s*if\s*\(frame_id\.ne\.cached_id(?:_r)?\)\s*then', line):
                line = line.replace(') then', '.or.native_epoch.ne.cached_epoch) then')
                result.append(line)
                if not real:
                    result += ['frame_map_active=frame_map_born',
                               'if(associated(native_metadata))then',
                               'if(allocated(native_metadata%frame_map))'
                               'frame_map_active=native_metadata%frame_map', 'endif']
                continue
            if not real:
                line = line.replace('btest(frame_id, frame_map_born(i))',
                                    'btest(frame_id, frame_map_active(i))')
            result.append(line)
            if re.match(r'(?i)\s*cached_id(?:_r)?\s*=\s*frame_id\s*$', line):
                result.append('cached_epoch=native_epoch')
        write(temporary, result)
        pattern = r'^\s{6}subroutine\s+'+name+r'\b[\s\S]*?^\s{6}end\s*$'
        source, count = re.subn(pattern, lambda _: temporary.read_text().rstrip('\n'),
                                source, flags=re.I|re.M)
        if count != 1:
            raise MadGraph5Error('Missing native frame bridge routine: '+name)
    temporary.unlink()
    if path.is_symlink():
        path.unlink()
    path.write_text(source)


def finalize(exporter):
    """Merge worker records, generate the DSO and replace legacy entry points."""
    root = Path(exporter.dir_path).resolve()
    records = [json.loads(p.read_text()) for p in sorted(
        (root/'SubProcesses').glob('P*/born_support.json'))]
    if not records:
        return
    support = root/'Source'/'BornSupport'
    support.mkdir(exist_ok=True)
    # A fixed-order output may intentionally omit a Born family required for
    # matching, or use splitting modes unsupported by MC@NLO. Preserve export,
    # but make the strict runtime query reject both missing and ambiguous sums.
    providers = {}
    for record in records:
        if record['directory'] == record['source']:
            providers[record['provider']] = record
    # An mg7 output has no Fortran Born: every provider answers from its
    # MadMatrix NLO Born library (dev/notes/nlo_mg7_fortran_free_phase3e.md,
    # "The Born part"); a Fortran output has the Fortran providers only
    mg7 = bool(exporter.opt.get('nlo_real_offload'))
    madmatrix = madmatrix_born_manifests(root, providers) if mg7 else {}
    if madmatrix:
        assign_madmatrix_slots(madmatrix, providers)
    running = madmatrix_running_blocks(madmatrix)
    # A running Born (or extra counterterm) also reads g' (GOTHER of the
    # couplings module), a dynamic input beside G
    for record in records:
        if madmatrix_running(madmatrix.get(record['provider'], {})):
            record['born_model_inputs'] = record['born_model_inputs'] + ['gother']
    histories = resolve_histories(records, strict=False)
    (support/'registry.json').write_text(json.dumps(dict(version=1, contexts=records,
        histories=histories), indent=2, sort_keys=True)+'\n')
    model_lines = expand(root/'Source'/'MODEL'/'coupl.inc')
    model_lines += expand(root/'Source'/'MODEL'/'input.inc')
    model_members, full_sizes = common_members(model_lines)
    if running:
        full_sizes['real'] += 1
        model_members.append(('gother', 'real', str(full_sizes['real'])))
    model_commons = {m.lower(): 'mcb_model_'+m.lower() for line in model_lines
                     for m in re.findall(r'(?i)common\s*/(\w+)/', line)}
    from madgraph.iolibs.model_state import build_model_state_layout
    model_layout = build_model_state_layout(root, records, exporter.model, model_members)
    dynamic_members = model_layout['dynamic_members']
    model_sizes = model_layout['sizes']['dynamic']
    (support/'model_state_layout.json').write_text(json.dumps(dict(
        fixed_members=model_layout['fixed_members'], dynamic_members=dynamic_members,
        fixed_sizes=model_layout['sizes']['fixed'], dynamic_sizes=model_sizes,
        manifest=model_layout['manifest']), indent=2, sort_keys=True)+'\n')
    signature = helicity_state_signature(root, records, exporter.model, dynamic_members,
                                         model_layout['fixed_members'])
    staged = {}
    for provider, record in sorted(providers.items()):
        if mg7:
            staged[provider] = write_madmatrix_provider(
                root, support, record, dynamic_members, model_commons, madmatrix[provider])
        else:
            write_provider(root, support, record, dynamic_members, model_commons,
                           cache_model_installation=(signature is not None and
                               not model_layout['manifest'].get('dynamic_writes')))
    write_madmatrix_table(support, madmatrix, providers)
    for record in records:
        write_metadata(root, support, record)
    write_api(support, records, providers, model_sizes, histories,
              model_layout, model_lines, model_commons, madmatrix=bool(madmatrix),
              running=bool(running), sudakovs=madmatrix_sudakovs(madmatrix))
    write_helicity_state_comparator(support/'mc_born_types.f90', dynamic_members, signature)
    write_amplitude_state_comparator(support/'mc_born_types.f90', dynamic_members, signature)
    (support/'helicity_signature.json').write_text(json.dumps(
        dict(mode='homogeneous_G' if signature else 'exact_compact_state', signature=signature),
        indent=2, sort_keys=True)+'\n')
    write_build(root, support, providers, model_commons, records, madmatrix=bool(madmatrix))
    write_model_revision_hook(root)
    for record in records:
        write_wrappers(root, record, dynamic_members, model_layout, (model_members, full_sizes),
                       staged=staged[record['provider']] if mg7 else None, running=running)
    from madgraph.iolibs import native_histories
    native_histories.export(root, records, histories)
    for record in records:
        frame_bridge = root/'SubProcesses'/record['directory']/'boost_to_frame.f'
        if frame_bridge.exists():
            write_native_frame_bridge(frame_bridge, mg7=mg7)
        reals = sorted((root/'SubProcesses'/record['directory']).glob('matrix_*.f'))
        if 'real_model_inputs' in record:
            if reals:
                raise MadGraph5Error('%s has the MadMatrix reals of an mg7 output, and '
                                     'Fortran reals %s, which nothing should have written.'
                                     % (record['directory'], ', '.join(p.name for p in reals)))
            continue
        for source in reals:
            write_real_helicity_filter(source)


def write_provider(root, support, record, model_members, model_commons,
                   cache_model_installation=False):
    """The Fortran provider of a Fortran output: a private copy of the P
    directory's Born; no caller-sized Born COMMON is shared."""
    source = root/'SubProcesses'/record['directory']
    pid = record['provider']
    directory = support/('p%d' % pid)
    directory.mkdir(exist_ok=True)
    write_fortran(directory/'helicity_sampler.f',
                  routine((source/'born_hel.f').read_text(), 'pickhelicitymc'))
    # EW interference routines query these immutable Born order tables in the
    # executable. They contain no amplitudes, mutable state or model functions.
    born_source = (source/'born.f').read_text()
    write_fortran(directory/'order_queries.f', sum((routine(born_source, name)
        for name in ('sqsoindexb', 'sqsoindexb_from_orders',
                     'getordpowfromindex_b', 'get_nsqso_b')), []))
    paths = [source/n for n in ('born.f', 'born_hel.f', 'sborn_sf.f', 'extra_cnt_wrapper.f')]
    paths += sorted(source.glob('b_sf_*.f')) + sorted(source.glob('born_cnt_*.f'))
    lines = []
    for path in paths:
        lines += expand(path)
    lines = scalar_provider_lines(lines)
    lines = without_routine(lines, 'pickhelicitymc')
    # Pure order helpers used by the Born and EW-Sudakov Born-order buffers.
    # The remaining event bookkeeping belongs to the executable.
    helper = (source/'splitorders_stuff.f').read_text()
    ew_helper = next(path for path in (source/'ewsudakov_functions.f',
                                      source/'ewsudakov_functions_dummy.f')
                     if path.exists())
    helper += '\n' + ew_helper.read_text()
    for name in ('orders_to_amp_split_pos', 'amp_split_pos_to_orders',
                 'orders_equal', 'get_lo2_orders'):
        temp = directory/'helper.f'
        write_fortran(temp, routine(helper, name))
        for include in ('orders.inc', 'amp_split_orders.inc'):
            (directory/include).write_text((source/include).read_text())
        lines += expand(temp)
        temp.unlink()
    lines = model_aware_helicity_filter(lines)
    lines = color_density_lines(lines, record, source)
    names = dict(model_commons)
    for line in lines:
        names.update((n.lower(), 'mcb%d_' % pid+n.lower()) for n in
                     re.findall(r'(?i)(?:subroutine|function|block\s+data)\s+(\w+)', line))
        for n in re.findall(r'(?i)common\s*/(\w+)/', line):
            names.setdefault(n.lower(), 'mcb%d_' % pid+n.lower())
    write_fortran(directory/'matrix.f', [rename(line, names) for line in lines])
    adapter = provider_adapter(record, source, model_members, cache_model_installation)
    write_fortran(directory/'adapter.f', [rename(line, names) for line in adapter])


def write_madmatrix_provider(root, support, record, model_members, model_commons, manifest):
    """The provider of an mg7 output: its adapter (madmatrix_provider), which
    answers from the MadMatrix NLO Born library alone. Returns what the
    facades of each context of the provider take from its source P
    directory's Fortran Born before write_wrappers removes it: PickHelicityMC
    and the Born order queries (pure tables), as lists of statements."""
    source = root/'SubProcesses'/record['directory']
    pid = record['provider']
    directory = support/('p%d' % pid)
    directory.mkdir(exist_ok=True)
    born_source = (source/'born.f').read_text()
    staged = dict(
        sampler=routine((source/'born_hel.f').read_text(), 'pickhelicitymc'),
        queries=sum((routine(born_source, name)
                     for name in ('sqsoindexb', 'sqsoindexb_from_orders',
                                  'getordpowfromindex_b', 'get_nsqso_b')), []))
    lines = madmatrix_provider(record, manifest, source, model_members)
    # The COMMONs of the includes are private to the provider, the model's
    # are those of the DSO (born_install_configuration)
    names = dict(model_commons)
    for line in lines:
        for name in re.findall(r'(?i)common\s*/(\w+)/', line):
            names.setdefault(name.lower(), 'mcb%d_' % pid+name.lower())
    write_fortran(directory/'adapter.f', [rename(line, names) for line in lines])
    return staged


def madmatrix_born_manifests(root, providers):
    """The nlo_born_manifest.json of every provider of an mg7 output: the
    MadMatrix NLO Born library of its Born (madmatrix/output.py), which
    must match the provider's Born. An mg7 output has no Fortran Born, so a
    missing or mismatched manifest stops the output.
    """
    found = {}
    for pid, record in sorted(providers.items()):
        path = root/'SubProcesses'/record['source']/'nlo_born_manifest.json'
        if not path.is_file():
            raise MadGraph5Error('The NLO Born of %s has no MadMatrix library '
                                 '(no nlo_born_manifest.json): use '
                                 '--me_exporter=fortran.' % record['source'])
        manifest = json.loads(path.read_text())
        reason = madmatrix_born_mismatch(record, manifest)
        if reason:
            raise MadGraph5Error('The MadMatrix library of the NLO Born of %s does not '
                                 'match its Born (%s): use --me_exporter=fortran.'
                                 % (record['source'], reason))
        found[pid] = manifest
    return found


def madmatrix_born_mismatch(r, m):
    """Why the Born of provider record r cannot use the MadMatrix library of
    manifest m, or None."""
    if m.get('fortran_reason'):
        return m['fortran_reason']
    if not m.get('library_process_id'):
        return 'no MadMatrix library'
    if m.get('version') != 1 or m.get('provider') != r['provider']:
        return 'the manifest belongs to another provider'
    names = m['split_order_names']
    if names != r['orders']:
        return 'coupling orders %s, not %s' % (names, r['orders'])
    if m['squared_orders'] != ([list(orders) for orders in r['born_orders']] or [[]]):
        return 'squared orders %s, not %s' % (m['squared_orders'], r['born_orders'])
    if (m['nexternal'] != r['nexternal']-1 or m['ncolor'] != r['ncolor'] or
            len(m.get('colors', ())) != m['nexternal'] or
            len(m['amplitude_orders']) != r['namps'] or
            len(m['squared_orders']) != r['nsqamps'] or
            len(m['fortran_helicity_rows']) != r['nhelicity'] or
            not 0 < m['ndiagrams'] <= r['ngraphs'] or
            len(m.get('diagram_amplitude_orders', ())) != m['ndiagrams'] or
            len(m.get('diagram_amplitudes', ())) != m['ndiagrams'] or
            not all(0 < a <= r['ngraphs'] for a in m['diagram_amplitudes'])):
        return 'dimensions'
    if m.get('ewsudakov') and madmatrix_physical_g(m):
        # they are evaluated at unit couplings (mc_born_madmatrix)
        return 'the EW Sudakov amplitudes need a Born that scales with g'
    if [s['sector'] for s in sorted(m['sectors'], key=lambda s: s['sector'])] != \
            list(range(1, len(r['sectors'])+1)):
        return 'FKS sectors'
    if not r['sectors'] and len(m['flavours']) != 1:
        return 'a Born without FKS sector with several flavour rows'
    squares = [[2*x for x in orders] for orders in m['amplitude_orders']]
    if any(s not in m['squared_orders'] for s in squares):
        return 'an amplitude order squared is not a squared order'
    pairs = {frozenset(pair) for pair in m['color_pairs']}
    if any((a != b and frozenset((a, b)) not in pairs) or
           (a == b and abs(m['colors'][a-1]) not in CASIMIRS)
           for a, b in madmatrix_colour_links(r, m)):
        return 'colour links'
    if any(s['spin_slot'] is not None and s['spin_slot'] >= len(m['spin_legs'])
           for s in m['sectors']):
        return 'spin-correlated legs'
    extras = m.get('extra_counterterms') or []
    if len(extras) != r.get('extra', 0):
        return '%d extra counterterms, not %d' % (len(extras), r.get('extra', 0))
    for number, x in enumerate(extras, 1):
        problem = madmatrix_extra_mismatch(r, x, number)
        if problem:
            return 'extra counterterm %d: %s' % (number, problem)
    return None


def madmatrix_colour_links(r, m):
    """The colour links (a, b) of provider record r that the library of
    manifest m serves: those of two coloured legs, either a pair of
    UMAMI_OUT_COLOR_CORRELATED or a massive leg with itself (C/2 times the
    Born). A correction without QCD registers its charge links there
    (me.color_links): those with a leg without colour have no colour request,
    and the provider takes its charge links from the charges."""
    colours = m['colors']
    return [[a, b] for a, b in r['links'] if colours[a-1] != 1 and colours[b-1] != 1]


def madmatrix_extra_mismatch(r, x, number):
    """Why the library x of extra counterterm number cannot serve provider
    record r (madmatrix_born_mismatch), or None."""
    if x.get('counterterm') != number or not x.get('library_process_id'):
        return 'no library'
    if x['split_order_names'] != r['orders']:
        return 'coupling orders %s, not %s' % (x['split_order_names'], r['orders'])
    orders = (r.get('extra_orders') or [None]*number)[number-1]
    if orders is not None and x['squared_orders'] != ([list(o) for o in orders] or [[]]):
        return 'squared orders %s, not %s' % (x['squared_orders'], orders)
    if (x['nexternal'] != r['nexternal']-1 or x['color_pairs'] or
            len(x.get('diagram_amplitude_orders', ())) != x['ndiagrams']):
        return 'dimensions'
    if any(not 1 <= s['sector'] <= len(r['sectors']) or 'identical' not in s or
           s['spin_slot'] >= len(x['spin_legs']) for s in x['sectors']):
        return 'FKS sectors'
    squares = [[2*v for v in orders] for orders in x['amplitude_orders']]
    if any(square not in x['squared_orders'] for square in squares):
        return 'an amplitude order squared is not a squared order'
    return None


def madmatrix_libraries(madmatrix):
    """Every MadMatrix library of the manifests madmatrix (provider ->
    nlo_born_manifest.json) with its slot in mmb_libraries: the Born of
    provider n at n, then the extra counterterms (their 'slot', set by
    assign_madmatrix_slots)."""
    libraries = []
    for pid, m in sorted(madmatrix.items()):
        libraries.append((pid, m))
        libraries += [(x['slot'], x) for x in m.get('extra_counterterms') or ()]
    return sorted(libraries, key=lambda item: item[0])


def assign_madmatrix_slots(madmatrix, providers):
    """Give each extra counterterm library, and the EW Sudakov amplitudes of
    each Born, a slot in mmb_libraries, after the providers'
    (madmatrix_libraries, madmatrix_sudakovs). Returns the number of slots."""
    slot = max(providers)
    for _, m in sorted(madmatrix.items()):
        for x in (m.get('extra_counterterms') or []) + (
                [m['ewsudakov']] if m.get('ewsudakov') else []):
            slot += 1
            x['slot'] = slot
    return slot


def madmatrix_sudakovs(madmatrix):
    """(provider, ewsudakov entry) of each manifest of madmatrix with EW
    Sudakov amplitudes: they are in the library of the Born, with a slot of
    their own ('slot') for their results."""
    return [(pid, m['ewsudakov']) for pid, m in sorted(madmatrix.items())
            if m.get('ewsudakov')]


def madmatrix_physical_g(m):
    """Is the library of manifest m (a Born or an extra counterterm)
    evaluated at the physical g: running, or not g**QCD at unit g
    (madmatrix/output.py, born_support.scales_as_qcd)?"""
    return bool(m.get('physical_g') or m.get('running'))


def madmatrix_running(m):
    """Is the Born of manifest m, or one of its extra counterterms,
    running (the g' of each request, GOTHER)?"""
    return bool(m.get('running')) or any(
        x.get('running') for x in m.get('extra_counterterms') or ())


def split_types_used(r):
    """The split types of provider record r that have counterterms (sborn)."""
    return [any(o in s['fks']['splitting_type'] for s in r['sectors']) for o in r['orders']]


def madmatrix_order_tables(r, m, source):
    """The amp_split positions of the Born's squared orders (0 for one that
    BORN_ORDERS leaves out of the cross section), and which of them each split
    type's counterterm keeps, as the Fortran Born computes them (sborn_amp,
    sb_sf_density: firsttime_setup) from orders.inc and amp_split_orders.inc:
    (positions, keep, counterterm positions), with keep[i][j] and counterterm
    positions[i][j] for squared order i and split type j (0 when not kept or
    without counterterm)."""
    names = m['split_order_names']
    text = '\n'.join(expand(source/'orders.inc'))

    def limits(name):
        match = re.search(r'(?i)data\s+%s\s*/([^/]*)/' % name, text)
        if not match:
            raise MadGraph5Error('No %s in %s' % (name.upper(), source/'orders.inc'))
        return [int(x) for x in match[1].split(',')]
    born, nlo = limits('born_orders'), limits('nlo_orders')
    amp = [list(orders) for orders in r['amp_orders']]
    used = split_types_used(r)
    # Positions with +2 on a split type: those of its counterterms (sborn_amp)
    # and, for QCD, of the colour links (sb_sf_density).
    shifted_types = [u or (name == 'QCD' and bool(r['links'])) for name, u in zip(names, used)]

    def position(orders):
        if list(orders) not in amp:
            raise MadGraph5Error('The squared order %s of the NLO Born of %s has no '
                                 'amp_split position' % (orders, r['source']))
        return amp.index(list(orders))+1
    positions, keep, shifted = [], [], []
    for orders in m['squared_orders']:
        positions.append(position(orders) if all(x <= limit for x, limit in zip(orders, born))
                         else 0)
        # A Born without FKS sector ([LOonly]) has no counterterm (sborn_amp
        # skips them)
        keep.append([bool(r['sectors']) and
                     all(orders[k] <= nlo[k]-(2 if k == j else 0) for k in range(len(names)))
                     for j in range(len(names))])
        shifted.append([position([o+(2 if k == j else 0) for k, o in enumerate(orders)])
                        if keep[-1][j] and shifted_types[j] else 0
                        for j in range(len(names))])
    return positions, keep, shifted


def madmatrix_provider(r, m, source, members):
    """mcb_provider_<n> of an mg7 output: the result of a Born request from
    the MadMatrix NLO Born library of provider n (mc_born_madmatrix). An mg7
    output has no Fortran Born: a request the library cannot serve is an
    error status, which the caller turns into a stop.

    The library gives, per flavour row and at unit couplings, the Born per
    squared order, its colour correlations and helicity-flip interferences,
    the helicity squares per amplitude order, the colour flows and the
    channel weights. Scaled by g**qcd*e**qed per squared order, they go
    through the post-processing of the Fortran Born (sborn_amp,
    sb_sf_density, sborn_sf, sborn_hel): its thresholds, order tables and
    normalisations. The order tables are computed here
    (madmatrix_order_tables). The colour link (m, n) of MadFKS is the colour
    correlation <T_m . T_n> of its pair, every leg taken as outgoing; that of
    a massive leg with itself is C/2 times the Born.

    A running Born (the manifest's running entry) is evaluated at the g and
    g' (GOTHER, the dynamic member gother) of the request, which key its
    cache, and is scaled by e**qed only.

    The routines: mcb_lookup_<n> finds or evaluates the cache entry of a point
    and gives the couplings that scale it; mcb_born_<n> and mcb_link_<n> turn
    an entry into the Born of a sector and into a colour link;
    mcb_direct_born_<n> and mcb_direct_link_<n> do both steps for sborn and
    sborn_sf, which ask for the same few points many times per event
    (dev/notes/nlo_born_simd_efficiency.md); mcb_provider_<n> answers any
    request.

    result%diagrams holds the channel weight of diagram d (the square of
    its first amplitude) at the number of its first amplitude, as the
    Fortran Born accumulates them: the Born multi-channel reads it there
    (mapconfig). The other entries, which the Fortran Born fills with its
    other amplitudes, stay 0: they are no channel.
    """
    pid = r['provider']
    n = r['nexternal']-1
    names = m['split_order_names']
    nsq, namp = len(m['squared_orders']), len(m['amplitude_orders'])
    nh, nc, ng, nd = r['nhelicity'], r['ncolor'], r['ngraphs'], m['ndiagrams']
    nsplit = len(names)
    # A Born without FKS sector ([LOonly]) is requested as sector 1, its only
    # flavour row
    sectors = (sorted(m['sectors'], key=lambda s: s['sector']) or
               [dict(sector=1, madmatrix_flavour_index=0, spin_slot=None)])
    flavours = [s['madmatrix_flavour_index'] for s in sectors]
    spins = [0 if s['spin_slot'] is None or s['spin_slot'] < 0 else s['spin_slot']+1
             for s in sectors]
    squares = [m['squared_orders'].index([2*x for x in orders])+1
               for orders in m['amplitude_orders']]
    # The pair of UMAMI_OUT_COLOR_CORRELATED of two legs (0 for a leg with
    # itself) and C/2 of every leg
    link = [[0]*n for _ in range(n)]
    for index, (a, b) in enumerate(m['color_pairs'], 1):
        link[a-1][b-1] = link[b-1][a-1] = index
    halves = [CASIMIRS.get(abs(colour), Fraction(0))/2 for colour in m['colors']]
    links = madmatrix_colour_links(r, m)
    power = {name: [orders[k] for orders in m['squared_orders']] for k, name in enumerate(names)}
    qcd, qed = power.get('QCD', [0]*nsq), power.get('QED', [0]*nsq)
    used = split_types_used(r)
    positions, keep, shifted = madmatrix_order_tables(r, m, source)
    running = bool(m.get('running'))
    physical = madmatrix_physical_g(m)
    coupl, gs, e, gx = madmatrix_couplings(r, source, members, running, any(qed))

    def ints(values):
        values = list(values)
        return '[%s]' % ','.join(str(int(v)) for v in values) if values else '[integer::]'

    def logicals(values):
        return '[%s]' % ','.join('.true.' if v else '.false.' for v in values)
    orders = expand(source/'orders.inc')
    modules = ['use mc_born_types', 'use mc_born_madmatrix', 'implicit none']
    sizes = ['integer,parameter::mm_nsq=%d,mm_namp=%d,mm_nh=%d,mm_nc=%d,mm_ng=%d,mm_nd=%d'
             % (nsq, namp, nh, nc, ng, nd)]
    flavour_table = ['integer,parameter::mm_flavour(%d)=%s' % (len(sectors), ints(flavours))]
    square_table = ['integer,parameter::mm_square(mm_namp)=%s' % ints(squares)]
    order_tables = [
        # The order tables of sborn_amp and sb_sf_density
        # (madmatrix_order_tables)
        'logical,parameter::mm_keep(nsplitorders,mm_nsq)=reshape(%s,[nsplitorders,mm_nsq])'
        % logicals(keep[i][j] for i in range(nsq) for j in range(nsplit)),
        'integer,parameter::mm_pos_cnt(mm_nsq,nsplitorders)=reshape(%s,[mm_nsq,nsplitorders])'
        % ints(shifted[i][j] for j in range(nsplit) for i in range(nsq)),
        'double precision,parameter::mm_tiny=1d-12']
    bad_sector = ['if(mm_sector.lt.1.or.mm_sector.gt.%d)then' % len(sectors),
                  'status=2', 'return', 'endif']
    # The colour links that the library serves
    if links:
        no_link = 'if(.not.(%s))then' % '.or.'.join(
            '((mm_m.eq.%d.and.mm_n.eq.%d).or.(mm_m.eq.%d.and.mm_n.eq.%d))' % (a, b, b, a)
            for a, b in links)
    else:
        no_link = 'if(.true.)then'
    key = ('mm_gs,mm_gx' if running else 'mm_gs,0d0') if physical else '0d0,0d0'
    # The entry of a point and what scales it
    lookup = ['subroutine mcb_lookup_%d(p,mm_sector,state,mm_entry,mm_w,mm_gs,mm_e,status)' % pid,
              *modules, *coupl, 'integer mm_sector,mm_entry,status',
              'type(BornModelState) state',
              'integer,parameter::mm_nsq=%d' % nsq,
              'double precision p(0:3,%d),mm_w(mm_nsq),mm_gs,mm_e,mm_gx' % n,
              *flavour_table,
              'integer,parameter::mm_qcd(mm_nsq)=%s' % ints(qcd),
              'integer,parameter::mm_qed(mm_nsq)=%s' % ints(qed),
              'integer mm_i',
              'logical,save::mm_known=.false.',
              'integer(8),save::mm_last_epoch',
              'double precision,save::mm_last_gs,mm_last_e,mm_last_w(mm_nsq)',
              'status=0', 'mm_entry=0', *bad_sector, e, gs,
              # The model and its couplings rarely change from one request to
              # the next: what depends on them alone is kept
              'if(.not.(mm_known.and.mm_gs.eq.mm_last_gs.and.mm_e.eq.mm_last_e'
              '.and.state%configuration_epoch.eq.mm_last_epoch))then',
              # mmb_ready and mmb_point stop the run when the library cannot
              # serve the request; mmb_ready checks that the e of the
              # electroweak powers is that of the library's model
              'if(.not.mmb_ready(%d,state%%configuration_epoch,%s))'
              'error stop "MG7 NLO Born: no MadMatrix library for provider %d"'
              % (pid, 'mm_e' if any(qed) else '0d0', pid),
              'do mm_i=1,mm_nsq',
              # a Born evaluated at the physical g is not rescaled by g
              'mm_w(mm_i)=mm_e**mm_qed(mm_i)' if physical else
              'mm_w(mm_i)=mm_gs**mm_qcd(mm_i)*mm_e**mm_qed(mm_i)',
              'enddo',
              'mm_last_epoch=state%configuration_epoch',
              'mm_last_gs=mm_gs', 'mm_last_e=mm_e', 'mm_last_w=mm_w', 'mm_known=.true.',
              'endif',
              # Prefetch: record the point; there is no entry to read. A Born
              # evaluated at the physical g is not prefetched: the prefetch
              # pass of a fixed-order cohort (fo_prefetch_draw) or of an MC one
              # (prepare_native_borns) does not set the scales the integrand
              # evaluates it at, which its g (and g' if running) depend on. It
              # is evaluated alone, with the g and g' of the request in its
              # cache key.
              'if(born_recording)then',
              *([] if physical else
                ['call mmb_record(%d,p,mm_flavour(mm_sector),state%%configuration_epoch,0d0,0d0)'
                 % pid]),
              'return', 'endif', *([gx] if running else []),
              'mm_entry=mmb_point(%d,p,mm_flavour(mm_sector),state%%configuration_epoch,%s)'
              % (pid, key), 'mm_w=mm_last_w', 'end']
    # The Born and its spin-correlated form per squared order (sborn_amp)
    born = ['subroutine mcb_born_%d(mm_entry,mm_sector,mm_w,ans,mm_split,mm_split_cnt,mm_cnt,'
            'mm_diagrams,mm_flows)' % pid,
            *modules, *orders, *sizes, 'integer mm_entry,mm_sector',
            'double precision mm_w(mm_nsq),ans,mm_split(amp_split_size)',
            'double complex mm_split_cnt(amp_split_size,2,nsplitorders),mm_cnt(2,nsplitorders)',
            'double precision mm_diagrams(mm_ng),mm_flows(mm_nc)',
            'integer,parameter::mm_spin(%d)=%s' % (len(sectors), ints(spins)),
            *square_table,
            'integer,parameter::mm_diagram_order(mm_nd)=%s'
            % ints(o+1 for o in m['diagram_amplitude_orders']),
            'integer,parameter::mm_diagram_amplitude(mm_nd)=%s' % ints(m['diagram_amplitudes']),
            'logical,parameter::mm_split_used(nsplitorders)=%s' % logicals(used),
            'integer,parameter::mm_pos(mm_nsq)=%s' % ints(positions), *order_tables,
            'integer mm_i,mm_j,mm_k,mm_slot',
            'double precision mm_ans(mm_nsq),mm_small,mm_re,mm_im',
            'double complex mm_flip(mm_nsq)', 'logical mm_flips(mm_nsq)',
            'type(MMBornLibrary),pointer::mm_lib',
            'mm_lib=>mmb_libraries(%d)' % pid,
            'mm_small=0d0',
            'do mm_i=1,mm_nsq',
            'mm_ans(mm_i)=mm_lib%so(mm_i,mm_entry)*mm_w(mm_i)',
            'mm_small=max(mm_small,abs(mm_ans(mm_i)))',
            'enddo',
            'mm_small=mm_small*mm_tiny',
            # mm_flips: abs(mm_flip) above mm_small; the modulus itself is
            # needed only when neither part decides
            'mm_flip=(0d0,0d0)', 'mm_flips=.false.',
            'mm_slot=mm_spin(mm_sector)',
            'if(mm_slot.gt.0)then',
            'do mm_i=1,mm_nsq',
            'mm_flip(mm_i)=dcmplx(mm_lib%spin(mm_i,mm_slot,mm_entry),'
            'mm_lib%spin(mm_i,mm_slot+mm_lib%nspin,mm_entry))*mm_w(mm_i)',
            'mm_re=abs(dble(mm_flip(mm_i)))', 'mm_im=abs(dimag(mm_flip(mm_i)))',
            'if(mm_re.gt.mm_small.or.mm_im.gt.mm_small)then',
            'mm_flips(mm_i)=.true.',
            'elseif(mm_re.gt.0d0.or.mm_im.gt.0d0)then',
            'mm_flips(mm_i)=abs(mm_flip(mm_i)).gt.mm_small',
            'endif',
            'enddo', 'endif',
            'ans=0d0', 'mm_split=0d0', 'mm_split_cnt=(0d0,0d0)', 'mm_cnt=(0d0,0d0)',
            'do mm_i=1,mm_nsq',
            'if(mm_pos(mm_i).eq.0)cycle',
            'ans=ans+mm_ans(mm_i)',
            'if(abs(mm_ans(mm_i)).gt.mm_small)mm_split(mm_pos(mm_i))=mm_ans(mm_i)',
            'enddo',
            'if(abs(ans).lt.mm_small)ans=0d0',
            'do mm_j=1,nsplitorders',
            'if(.not.mm_split_used(mm_j))cycle',
            'do mm_i=1,mm_nsq',
            'if(.not.mm_keep(mm_j,mm_i))cycle',
            'mm_cnt(1,mm_j)=mm_cnt(1,mm_j)+mm_ans(mm_i)',
            'mm_cnt(2,mm_j)=mm_cnt(2,mm_j)+mm_flip(mm_i)',
            'if(abs(mm_ans(mm_i)).gt.mm_small)mm_split_cnt(mm_pos_cnt(mm_i,mm_j),1,mm_j)=mm_ans(mm_i)',
            'if(mm_flips(mm_i))mm_split_cnt(mm_pos_cnt(mm_i,mm_j),2,mm_j)=mm_flip(mm_i)',
            'enddo',
            'if(abs(dble(mm_cnt(1,mm_j))).lt.mm_small)mm_cnt(1,mm_j)=(0d0,0d0)',
            'if(mm_slot.gt.0)then',
            'mm_re=abs(dble(mm_cnt(2,mm_j)))', 'mm_im=abs(dimag(mm_cnt(2,mm_j)))',
            'if(mm_re.lt.mm_small.and.mm_im.lt.mm_small)then',
            'if(abs(mm_cnt(2,mm_j)).lt.mm_small)mm_cnt(2,mm_j)=(0d0,0d0)',
            'endif', 'endif',
            'enddo',
            # Channel weights, each diagram with the couplings of its order
            'mm_diagrams=0d0',
            'do mm_i=1,mm_nd',
            'mm_diagrams(mm_diagram_amplitude(mm_i))=mm_lib%amp2(mm_i,mm_entry)*'
            'mm_w(mm_square(mm_diagram_order(mm_i)))',
            'enddo',
            # Colour flows summed over the amplitude orders (jamp2), up to a
            # positive factor of the point (mc_born_madmatrix averages those of
            # one amplitude order as the Born), which their users divide out
            # (get_born_flow_weights)
            'do mm_k=1,mm_nc',
            'mm_flows(mm_k)=0d0',
            'do mm_j=1,mm_namp',
            'mm_flows(mm_k)=mm_flows(mm_k)+mm_lib%flows(mm_j,mm_k,mm_entry)*mm_w(mm_square(mm_j))',
            'enddo', 'enddo', 'end']
    # A colour link (sb_sf_density and sborn_sf): the colour correlation of
    # its pair, or C/2 times the Born for a massive leg with itself
    link_lines = [
        'subroutine mcb_link_%d(mm_entry,mm_m,mm_n,mm_w,mm_gs,ans,mm_soft,mm_split_cnt)' % pid,
        *modules, *orders, 'integer mm_entry,mm_m,mm_n',
        'integer,parameter::mm_nsq=%d' % nsq,
        'double precision mm_w(mm_nsq),mm_gs,ans,mm_soft(amp_split_size)',
        'double complex mm_split_cnt(amp_split_size,2,nsplitorders)',
        'integer,parameter::mm_link(%d,%d)=reshape(%s,[%d,%d])'
        % (n, n, ints(link[a][b] for b in range(n) for a in range(n)), n, n),
        'double precision,parameter::mm_half_casimir(%d)=[%s]'
        % (n, ','.join('%dd0/%dd0' % (h.numerator, h.denominator) for h in halves)),
        *order_tables,
        'integer mm_i,mm_l', 'double precision mm_ans(mm_nsq),mm_small',
        'type(MMBornLibrary),pointer::mm_lib',
        'mm_lib=>mmb_libraries(%d)' % pid,
        'mm_l=mm_link(mm_m,mm_n)',
        'mm_small=0d0',
        'do mm_i=1,mm_nsq',
        'if(mm_l.gt.0)then',
        'mm_ans(mm_i)=mm_lib%links(mm_i,mm_l,mm_entry)*mm_w(mm_i)',
        'else',
        'mm_ans(mm_i)=mm_half_casimir(mm_m)*mm_lib%so(mm_i,mm_entry)*mm_w(mm_i)',
        'endif',
        'mm_small=max(mm_small,abs(mm_ans(mm_i)))',
        'enddo',
        'mm_small=mm_small*mm_tiny',
        'ans=0d0', 'mm_split_cnt=(0d0,0d0)',
        'do mm_i=1,mm_nsq',
        'if(.not.mm_keep(qcd_pos,mm_i))cycle',
        'ans=ans+mm_ans(mm_i)',
        'if(abs(mm_ans(mm_i)).gt.mm_small)'
        'mm_split_cnt(mm_pos_cnt(mm_i,qcd_pos),1,qcd_pos)=mm_ans(mm_i)',
        'enddo',
        'if(abs(ans).lt.mm_small)ans=0d0',
        'ans=ans*mm_gs**2',
        'mm_soft=dble(mm_split_cnt(:,1,qcd_pos))*mm_gs**2', 'end']
    # What sborn and sborn_sf call: the results go from the cache entry to
    # their arguments. Zero in record mode: the caller asks again.
    answer = ['integer mm_sector,status,mm_entry', 'type(BornModelState) state',
              'double precision p(0:3,%d),ans' % n,
              'double precision mm_w(%d),mm_gs,mm_e' % nsq,
              'double complex mm_split_cnt(amp_split_size,2,nsplitorders)']
    find = ['call mcb_lookup_%d(p,mm_sector,state,mm_entry,mm_w,mm_gs,mm_e,status)' % pid,
            'if(status.ne.0)return', 'if(mm_entry.eq.0)then', 'ans=0d0',
            'mm_split_cnt=(0d0,0d0)']
    direct = ['subroutine mcb_direct_born_%d(p,mm_sector,state,ans,mm_split,mm_split_cnt,mm_cnt,'
              'mm_diagrams,mm_flows,status)' % pid,
              'use mc_born_types', 'implicit none', *orders, *answer,
              'double precision mm_split(amp_split_size),mm_diagrams(%d),mm_flows(%d)' % (ng, nc),
              'double complex mm_cnt(2,nsplitorders)', *find,
              'mm_split=0d0', 'mm_cnt=(0d0,0d0)', 'mm_diagrams=0d0', 'mm_flows=0d0',
              'return', 'endif',
              'call mcb_born_%d(mm_entry,mm_sector,mm_w,ans,mm_split,mm_split_cnt,mm_cnt,'
              'mm_diagrams,mm_flows)' % pid, 'end',
              'subroutine mcb_direct_link_%d(p,mm_sector,state,mm_m,mm_n,ans,mm_soft,'
              'mm_split_cnt,status)' % pid,
              'use mc_born_types', 'implicit none', *orders, 'integer mm_m,mm_n', *answer,
              'double precision mm_soft(amp_split_size)',
              'status=4', no_link, 'return', 'endif', *find, 'mm_soft=0d0', 'return', 'endif',
              'call mcb_link_%d(mm_entry,mm_m,mm_n,mm_w,mm_gs,ans,mm_soft,mm_split_cnt)' % pid,
              'end']
    # Any request (born_evaluate)
    extras = m.get('extra_counterterms') or []
    lines = ['subroutine mcb_provider_%d(context,p,state,request,result,status)' % pid,
             *modules, *orders, *coupl,
             'integer context,status', 'type(BornModelState) state',
             'type(BornRequest) request', 'type(BornResult) result',
             'double precision p(0:3,%d)' % n, *sizes, *flavour_table,
             'integer,parameter::mm_hel(mm_nh)=%s' % ints(m['fortran_helicity_rows']),
             *square_table,
             'integer mm_entry,mm_i,mm_j,mm_k,mm_sector,mm_m,mm_n',
             'double precision mm_w(mm_nsq),mm_gs,mm_e,mm_charge',
             'double precision mm_hel_split(mm_nsq,mm_nh)',
             'type(MMBornLibrary),pointer::mm_lib',
             'status=0', 'mm_sector=request%sector', 'mm_m=request%m', 'mm_n=request%n',
             *bad_sector]
    if not r['sectors']:
        # A Born without FKS sector has no colour or charge link
        lines += ['if(request%colour.or.request%charge)then', 'status=4', 'return', 'endif']
    lines += ['if(request%colour)then', no_link, 'status=4', 'return', 'endif', 'endif',
              # The single-helicity Born of the Fortran EW Sudakov: an mg7
              # output has request%sudakov instead
              'if(request%single_helicity.gt.0)then',
              'status=4', 'return', 'endif',
              *(madmatrix_sudakov(pid, m, e, gs) if m.get('ewsudakov') else
                ['if(request%sudakov)then', 'status=4', 'return', 'endif']),
              # An extra counterterm: its own library (madmatrix_extra)
              'if(request%extra.gt.0)then',
              'select case(request%extra)',
              *[line for x in extras for line in
                ('case(%d)' % x['counterterm'],
                 'call mcb_extra_%d_%d(p,state,request,result,status)'
                 % (pid, x['counterterm']))],
              'case default', 'status=4', 'end select', 'return', 'endif',
              'call mcb_lookup_%d(p,mm_sector,state,mm_entry,mm_w,mm_gs,mm_e,status)' % pid,
              'if(status.ne.0)return',
              # Recorded by the prefetch: zeros of the shapes the caller copies
              'if(mm_entry.eq.0)then',
              'call born_recorded_result(result,amp_split_size,nsplitorders,mm_ng,mm_nc,mm_namp)',
              'return', 'endif',
              'call born_shape_result(result,amp_split_size,nsplitorders,mm_ng,mm_nc,mm_namp)',
              'call mcb_born_%d(mm_entry,mm_sector,mm_w,result%%born,result%%amplitudes,'
              'result%%split_counterterms,result%%counterterms,result%%diagrams,result%%flows)' % pid,
              'mm_lib=>mmb_libraries(%d)' % pid,
              # The colour flows per amplitude order (jamp2b)
              'do mm_k=1,mm_nc', 'do mm_j=1,mm_namp',
              'result%flow_orders(mm_k,mm_j)=mm_lib%flows(mm_j,mm_k,mm_entry)*mm_w(mm_square(mm_j))',
              'enddo', 'enddo',
              # Helicity squares per squared order of an amplitude order with
              # itself, in the rows of the Fortran Born (sborn_hel)
              'if(request%helicities)then',
              'result%has_helicities=.true.',
              'mm_hel_split=0d0',
              'do mm_k=1,mm_nh',
              'do mm_j=1,mm_namp',
              'mm_hel_split(mm_square(mm_j),mm_k)=mm_lib%hel(mm_j,mm_hel(mm_k),mm_entry)*mm_w(mm_square(mm_j))',
              'enddo', 'enddo',
              'result%helicities=sum(mm_hel_split,dim=1)',
              'result%helicity_orders=mm_hel_split',
              'endif',
              'if(request%colour)then',
              'result%has_soft=.true.',
              'call mcb_link_%d(mm_entry,mm_m,mm_n,mm_w,mm_gs,result%%correlation,result%%soft,'
              'result%%split_counterterms)' % pid,
              'endif',
              # A charge link (sborn_sf), from the QED counterterm of the Born
              'if(request%charge)then',
              'result%has_soft=.true.',
              'mm_charge=request%charges(mm_m)*request%charges(mm_n)',
              'if((mm_m.le.%d.and.mm_n.gt.%d).or.(mm_n.le.%d.and.mm_m.gt.%d))'
              'mm_charge=-mm_charge' % ((r['nincoming'],)*4),
              'if(mm_m.eq.mm_n)mm_charge=mm_charge/2d0',
              'result%correlation=dble(result%counterterms(1,qed_pos))*mm_charge*mm_e**2',
              'result%soft=dble(result%split_counterterms(:,1,qed_pos))*mm_charge*mm_e**2',
              'endif',
              'end']
    if 'QED' not in names:
        # No QED split type: no charge links (sborn_sf would index QED_POS=-1)
        start = lines.index('if(request%charge)then')
        end = lines.index('endif', start)
        lines[start:end+1] = ['if(request%charge)then', 'status=4', 'return', 'endif']
    lines = lookup+born+link_lines+direct+lines
    for x in extras:
        lines += madmatrix_extra(r, x, source, members)
    return lines


def madmatrix_sudakov(pid, m, e, gs):
    """The statements of mcb_provider_<pid> that answer an EW Sudakov request
    (request%sudakov), from the slot of its amplitudes (mc_born_madmatrix):
    the sums of the LO1 blocks and the derivative of the LO1, and the LO2,
    scaled by the couplings of their squared orders. The derivative is
    already at the e of the card."""
    sudakov = m['ewsudakov']
    slot = sudakov['slot']

    def scale(key, electroweak=True):
        orders = dict(zip(m['split_order_names'], sudakov[key] or ()))
        return '*mm_gs**%d' % orders.get('QCD', 0) + (
            '*mm_e**%d' % orders.get('QED', 0) if electroweak else '')
    return ['if(request%sudakov)then', e,
            'if(.not.mmb_ready(%d,state%%configuration_epoch,mm_e))'
            'error stop "MG7 NLO Born: no EW Sudakov amplitudes for provider %d"' % (slot, pid),
            'if(born_recording)then',
            'call mmb_record(%d,p,mm_flavour(request%%sector),state%%configuration_epoch,0d0,0d0)'
            % slot,
            'return', 'endif', gs,
            'mm_entry=mmb_point(%d,p,mm_flavour(request%%sector),state%%configuration_epoch,0d0,0d0)'
            % slot,
            'mm_lib=>mmb_libraries(%d)' % slot,
            'mm_i=mm_lib%nsums',
            'result%%sudakov=mm_lib%%sums(:mm_i,mm_entry)%s' % scale('lo1'),
            'result%%sudakov_lo2=mm_lib%%sums(mm_i+1,mm_entry)%s' % scale('lo2'),
            'result%%sudakov_derivative=mm_lib%%sums(mm_i+2,mm_entry)%s' % scale('lo1', False),
            'return', 'endif']


def madmatrix_couplings(r, source, members, running, electroweak):
    """The g, e (GAL(1), as the NLO reals) and g' of a request of provider
    record r, for madmatrix_provider and madmatrix_extra: the model COMMONs
    they read (the statements of coupl.inc, or none), and the assignments of
    mm_gs, mm_e and mm_gx (None unless running). g and e come from the
    request's state when they are dynamic, else from the model COMMONs of
    the active configuration; g' (GOTHER) is dynamic."""
    strong = next((index for name, kind, index in members if name == 'g' and kind == 'real'), None)
    weak = next((index for name, kind, index in members if name == 'gal' and kind == 'complex'), None)
    extra = next((index for name, kind, index in members if name == 'gother' and kind == 'real'), None)
    if running and (strong is None or extra is None):
        raise MadGraph5Error('The running NLO Born of %s needs g and gother in the '
                             'dynamic model state' % r['source'])
    coupl = expand(source/'coupl.inc')
    has_gal = any(re.search(r'(?i)\bgal\s*\(', line) for line in coupl)
    gs = 'mm_gs=state%%real_values(%s)' % strong if strong is not None else 'mm_gs=g'
    if weak is not None:
        e = 'mm_e=dble(state%%complex_values(%s))' % str(weak).split(':')[0]
    elif has_gal:
        e = 'mm_e=dble(gal(1))'
    elif not electroweak:
        e = 'mm_e=1d0'
    else:
        raise MadGraph5Error('No GAL for the electroweak powers of the NLO Born of %s'
                             % r['source'])
    gx = 'mm_gx=state%%real_values(%s)' % extra if running else None
    needed = strong is None or e == 'mm_e=dble(gal(1))'
    return (coupl if needed else []), gs, e, gx


def identical_particle_factor(process, pdgs):
    """Process.identical_particle_factor of process with the leg PDGs pdgs
    (in the order of get_legs_with_decays), as
    export_fks.get_flavor_denominator_factors rebuilds a physical row."""
    counts = {}
    for leg, pdg in zip(process.get_legs_with_decays(), pdgs):
        if leg.get('state'):
            key = (pdg, tuple(leg.get('polarization')))
            counts[key] = counts.get(key, 0)+1
    factor = 1
    for count in counts.values():
        for k in range(2, count+1):
            factor *= k
    return factor


def madmatrix_extra_tables(r, x, source):
    """For each squared order i of extra counterterm x and split type j:
    whether its counterterm keeps it and its amp_split position (0 when not
    kept), as born_cnt_<k>.f's SBORN_CNT<k> computes them (KEEP_ORDER_CNT,
    ORDERS_TO_AMP_SPLIT_POS): every split type, its order lowered by 2."""
    names = x['split_order_names']
    text = '\n'.join(expand(source/'orders.inc'))
    match = re.search(r'(?i)data\s+nlo_orders\s*/([^/]*)/', text)
    if not match:
        raise MadGraph5Error('No NLO_ORDERS in %s' % (source/'orders.inc'))
    nlo = [int(v) for v in match[1].split(',')]
    amp = [list(orders) for orders in r['amp_orders']]
    keep, shifted = [], []
    for orders in x['squared_orders']:
        keep.append([all(orders[k] <= nlo[k]-(2 if k == j else 0) for k in range(len(names)))
                     for j in range(len(names))])
        positions = []
        for j in range(len(names)):
            target = [o+(2 if k == j else 0) for k, o in enumerate(orders)]
            if keep[-1][j] and target not in amp:
                raise MadGraph5Error(
                    'The squared order %s of extra counterterm %d of the NLO Born of %s '
                    'has no amp_split position' % (target, x['counterterm'], r['source']))
            positions.append(amp.index(target)+1 if keep[-1][j] else 0)
        shifted.append(positions)
    return keep, shifted


def madmatrix_extra(r, x, source, members):
    """mcb_extra_<n>_<k>: extra counterterm k of provider n (extra_cnt) from
    its MadMatrix library x (madmatrix/output.py, generate_extra_counterterm):
    per split type j, the sum over the squared orders it keeps of the Born
    and of its spin-correlated form at the sector's leg ij, and their
    amp_split entries, with the thresholds of born_cnt_<k>.f's SBORN_CNT<k>.
    The library averages with the identical-particle factor of its own
    row, born_cnt_<k>.f (IDEN_VALUES) with that of the sector's Born row:
    mm_sym, the first over the second (the sector's 'identical'). Not
    prefetched: the extra counterterms are evaluated alone."""
    pid, number, slot = r['provider'], x['counterterm'], x['slot']
    n = r['nexternal']-1
    names = x['split_order_names']
    nsq, nsplit, nsec = len(x['squared_orders']), len(names), len(r['sectors'])
    flavours, spins = [-1]*nsec, [0]*nsec
    symmetry = ['1d0']*nsec
    for sector in x['sectors']:
        flavours[sector['sector']-1] = sector['madmatrix_flavour_index']
        spins[sector['sector']-1] = 0 if sector['spin_slot'] < 0 else sector['spin_slot']+1
        own, born = sector['identical']
        if own != born:
            symmetry[sector['sector']-1] = '%dd0/%dd0' % (own, born)
    power = {name: [orders[k] for orders in x['squared_orders']] for k, name in enumerate(names)}
    qcd, qed = power.get('QCD', [0]*nsq), power.get('QED', [0]*nsq)
    keep, shifted = madmatrix_extra_tables(r, x, source)
    running = bool(x.get('running'))
    physical = madmatrix_physical_g(x)
    coupl, gs, e, gx = madmatrix_couplings(r, source, members, running, any(qed))

    def ints(values):
        values = list(values)
        return '[%s]' % ','.join(str(int(v)) for v in values) if values else '[integer::]'

    def logicals(values):
        return '[%s]' % ','.join('.true.' if v else '.false.' for v in values)
    lines = ['subroutine mcb_extra_%d_%d(p,state,request,result,status)' % (pid, number),
             'use mc_born_types', 'use mc_born_madmatrix', 'implicit none']
    lines += expand(source/'orders.inc')
    lines += coupl
    lines += ['integer status', 'type(BornModelState) state',
              'type(BornRequest) request', 'type(BornResult) result',
              'double precision p(0:3,%d)' % n,
              'integer,parameter::mm_nsq=%d,mm_nsec=%d' % (nsq, nsec),
              'integer,parameter::mm_flavour(mm_nsec)=%s' % ints(flavours),
              'integer,parameter::mm_spin(mm_nsec)=%s' % ints(spins),
              'double precision,parameter::mm_sym(mm_nsec)=[%s]' % ','.join(symmetry),
              'integer,parameter::mm_qcd(mm_nsq)=%s' % ints(qcd),
              'integer,parameter::mm_qed(mm_nsq)=%s' % ints(qed),
              'logical,parameter::mm_keep(nsplitorders,mm_nsq)=reshape(%s,[nsplitorders,mm_nsq])'
              % logicals(keep[i][j] for i in range(nsq) for j in range(nsplit)),
              'integer,parameter::mm_pos_cnt(mm_nsq,nsplitorders)=reshape(%s,[mm_nsq,nsplitorders])'
              % ints(shifted[i][j] for j in range(nsplit) for i in range(nsq)),
              'double precision,parameter::mm_tiny=1d-12',
              'integer mm_entry,mm_i,mm_j,mm_slot',
              'double precision mm_w(mm_nsq),mm_gs,mm_gx,mm_e,mm_max',
              'double complex mm_ans(2,mm_nsq),mm_cnt(2,nsplitorders)',
              'double complex mm_split_cnt(amp_split_size,2,nsplitorders)',
              'type(MMBornLibrary),pointer::mm_lib',
              'status=0', 'result%has_extra=.true.',
              # The prefetch pass records the Born only
              'if(born_recording)then',
              'result%extra=(0d0,0d0)', 'result%split_counterterms=(0d0,0d0)',
              'return', 'endif',
              'if(request%sector.lt.1.or.request%sector.gt.mm_nsec)then',
              'status=4', 'return', 'endif',
              'if(mm_flavour(request%sector).lt.0)then', 'status=4', 'return', 'endif',
              e,
              'if(.not.mmb_ready(%d,state%%configuration_epoch,%s))'
              'error stop "MG7 NLO Born: no MadMatrix library for extra counterterm %d of provider %d"'
              % (slot, 'mm_e' if any(qed) else '0d0', number, pid),
              gs]
    if running:
        lines += [gx]
    key = ('mm_gs,mm_gx' if running else 'mm_gs,0d0') if physical else '0d0,0d0'
    lines += ['mm_entry=mmb_point(%d,p,mm_flavour(request%%sector),state%%configuration_epoch,%s)'
              % (slot, key),
              'mm_lib=>mmb_libraries(%d)' % slot,
              'do mm_i=1,mm_nsq',
              'mm_w(mm_i)=mm_e**mm_qed(mm_i)*mm_sym(request%sector)' if physical else
              'mm_w(mm_i)=mm_gs**mm_qcd(mm_i)*mm_e**mm_qed(mm_i)*mm_sym(request%sector)',
              'enddo',
              'mm_slot=mm_spin(request%sector)',
              'mm_max=0d0',
              'do mm_i=1,mm_nsq',
              'mm_ans(1,mm_i)=mm_lib%so(mm_i,mm_entry)*mm_w(mm_i)',
              'mm_ans(2,mm_i)=(0d0,0d0)',
              'if(mm_slot.gt.0)mm_ans(2,mm_i)=dcmplx(mm_lib%spin(mm_i,mm_slot,mm_entry),'
              'mm_lib%spin(mm_i,mm_slot+mm_lib%nspin,mm_entry))*mm_w(mm_i)',
              'mm_max=max(mm_max,abs(mm_ans(1,mm_i)))',
              'enddo',
              'mm_split_cnt=(0d0,0d0)',
              'do mm_j=1,nsplitorders',
              'mm_cnt(1:2,mm_j)=(0d0,0d0)',
              'do mm_i=1,mm_nsq',
              'if(.not.mm_keep(mm_j,mm_i))cycle',
              'if(abs(mm_ans(1,mm_i)).gt.mm_max*mm_tiny)then',
              'mm_cnt(1,mm_j)=mm_cnt(1,mm_j)+mm_ans(1,mm_i)',
              'mm_cnt(2,mm_j)=mm_cnt(2,mm_j)+mm_ans(2,mm_i)',
              'mm_split_cnt(mm_pos_cnt(mm_i,mm_j),1,mm_j)=mm_ans(1,mm_i)',
              'endif',
              'if(abs(mm_ans(2,mm_i)).gt.mm_max*mm_tiny)'
              'mm_split_cnt(mm_pos_cnt(mm_i,mm_j),2,mm_j)=mm_ans(2,mm_i)',
              'enddo',
              'if(abs(mm_cnt(1,mm_j)).lt.mm_max*mm_tiny)mm_cnt(1,mm_j)=(0d0,0d0)',
              'if(abs(mm_cnt(2,mm_j)).lt.mm_max*mm_tiny)mm_cnt(2,mm_j)=(0d0,0d0)',
              'enddo',
              'result%extra=mm_cnt', 'result%split_counterterms=mm_split_cnt',
              'end']
    return lines


def madmatrix_running_blocks(madmatrix):
    """The param_card blocks of the running Borns of an mg7 output (the
    running entries of their manifests), each with the Fortran variable of
    its scale, in the order of mmb_running_blocks."""
    blocks = {}
    for _, m in madmatrix_libraries(madmatrix):
        for entry in m.get('running') or ():
            blocks.setdefault(entry['block'], entry['scale'])
    return blocks


def write_madmatrix_table(support, madmatrix, providers):
    """mc_born_madmatrix_table.inc: the library of each provider with one,
    and the param_card blocks of the running Borns."""
    path = support/'mc_born_madmatrix_table.inc'
    if not madmatrix:
        if path.exists():
            path.unlink()
        return
    def ints(values):
        values = list(values)
        return '[%s]' % ','.join(str(int(v)) for v in values) if values else '[integer::]'
    blocks = list(madmatrix_running_blocks(madmatrix))
    libraries = madmatrix_libraries(madmatrix)
    lines = ['subroutine register_libraries()',
             'allocate(mmb_libraries(%d))' % max(
                 [max(providers)] + [slot for slot, _ in libraries] +
                 [sudakov['slot'] for _, sudakov in madmatrix_sudakovs(madmatrix)]),
             'mmb_running_blocks = [character(len=64) :: %s]'
             % ', '.join("'%s'" % block for block in blocks)]
    for pid, m in libraries:
        nsq = len(m['squared_orders'])
        names = m['split_order_names']
        powers = [m['squared_orders'][i][k] for k in range(len(names)) for i in range(nsq)]
        squares = [m['squared_orders'].index([2*x for x in orders])
                   for orders in m['amplitude_orders']]
        lines += ["call describe(mmb_libraries(%d), '%s', '%s', '%s', '%s', &" %
                  (pid, m['library_process_id'], m['library_model'], m['process_fingerprint'],
                   ','.join(names)),
                  "     '%s', &" % m['color_basis_fingerprint'],
                  '     %d, %d, %d, %d, %d, %d, %d, %d, &' %
                  (m['nexternal'], nsq, len(m['amplitude_orders']), len(m['helicities']),
                   len(m['color_pairs']), len(m['spin_legs']), m['ncolor'], m['ndiagrams']),
                  '     %s, %s, &' % (ints(powers), ints(squares)),
                  '     %s, &' % ints(m['diagram_amplitude_orders']),
                  '     %s, %s, &' % (ints(leg for pair in m['color_pairs'] for leg in pair),
                                       ints(m['spin_legs'])),
                  '     %s, %s)' % (ints(blocks.index(entry['block'])+1
                                        for entry in m.get('running') or ()),
                                    '.true.' if madmatrix_physical_g(m) else '.false.')]
    for pid, sudakov in madmatrix_sudakovs(madmatrix):
        # After its Born, whose description it takes
        lines += ['call describe_sudakov(mmb_libraries(%d), %d, &' % (sudakov['slot'], pid),
                  '     [character(len=16) :: %s], &' % ', '.join(
                      "'%s'" % name for name, _ in sudakov['parameters']),
                  '     %s)' % ints(component for _, component in sudakov['parameters'])]
    lines += ['end subroutine register_libraries']
    path.write_text('\n'.join('  '+line for line in lines)+'\n')


def color_density_declarations(record):
    pairs = record['ncolor']*(record['ncolor']+1)//2
    return ['double precision colour_density(%d,%d)' % (pairs, record['nsqamps']),
            'logical accumulating_colour_density',
            'common/c_born_colour_density/colour_density,accumulating_colour_density']


def color_density_lines(lines, record, source):
    """Use one real helicity-summed density for every soft colour insertion.

    The original Born contraction and spin interference keep their arithmetic
    order. Only the links change: their exact matrices act on the packed Born
    density, with no per-link helicity loop or reconstruction of amplitudes.
    """
    matrices = record.get('colour_matrices')
    if not matrices:
        return lines
    pairs = record['ncolor']*(record['ncolor']+1)//2
    for index in range(1, len(matrices)+1):
        for name in ('sb_sf_%03d', 'sb_sf_%03d_splitorders', 'b_sf_%03d'):
            lines = without_routine(lines, name % index)
    result, current = [], ''
    for line in lines:
        match = re.match(r'(?i)\s*(?:recursive\s+)?subroutine\s+(\w+)', line)
        if match:
            current = match[1].lower()
        line = re.sub(r'(?i)call sb_sf_(\d+)\(p_born,wgt_col\)',
                      lambda m: 'call sb_sf_density(%d,wgt_col)' % int(m[1]), line)
        line = re.sub(r'(?i)call sb_sf_(\d+)\(p_born,wgt_col,ret_amp_split_cnt,\s*loc_saveamp\)',
                      lambda m: 'call sb_sf_density(%d,wgt_col)\nret_amp_split_cnt=amp_split_cnt' % int(m[1]), line)
        if current == 'born' and re.match(r'(?i)\s*do\s+m\s*=\s*1,\s*nampso', line):
            # Once per actual helicity, before the ordinary colour sum.
            # The later JAMPH contraction is the spin-correlated Born.
            if not any('colour_density(CF_INDEX' in s for s in result):
                result += ['if(accumulating_colour_density)then',
                           'do m=1,nampso', 'do n=1,nampso',
                           'colour_density_order=SQSOINDEXB(m,n)', 'CF_INDEX=0',
                           'do i=1,ncolor', 'do j=i,ncolor', 'CF_INDEX=CF_INDEX+1',
                           'colour_density(CF_INDEX,colour_density_order)='
                           'colour_density(CF_INDEX,colour_density_order)+'
                           'dble(jamp(j,m)*dconjg(jamp(i,n)))',
                           'enddo', 'enddo', 'enddo', 'enddo', 'endif']
        result.extend(line.splitlines())
        if current in ('born', 'sborn_splitorders') and re.match(r'(?i)\s*implicit none\s*$', line):
            result += color_density_declarations(record)
            if current == 'born':
                result += ['integer colour_density_order']
        if current == 'sborn_splitorders' and re.match(r'(?i)\s*iden\s*=', line):
            result += ['colour_density=0d0', 'accumulating_colour_density=.true.']
        if current == 'sborn_splitorders' and re.match(r'(?i)\s*calculatedborn\s*=\s*\.true\.', line):
            result += ['accumulating_colour_density=.false.']
        if line.strip().lower() == 'end':
            current = ''
    result += ['subroutine sb_sf_density(link,ans_summed)', 'implicit none',
               *expand(source/'orders.inc'), 'integer link,i,j,iden,nfksprocess',
               'common/c_nfksprocess/nfksprocess',
               'double precision ans_summed,ans(%d),max_val' % record['nsqamps'],
               'double precision,parameter::tiny=1d-12',
               'double precision,parameter::cf(%d,%d)=reshape([%s],[%d,%d])' %
               (pairs, len(matrices), ','.join('%sd0/%sd0' % tuple(value)
                    for matrix in matrices for value in matrix), pairs, len(matrices)),
               'logical keep_order_cnt(nsplitorders,%d)' % record['nsqamps'],
               'common/c_keep_order_cnt/keep_order_cnt',
               'integer amp_orders(nsplitorders)',
               'integer GETORDPOWFROMINDEX_B,orders_to_amp_split_pos']
    result += color_density_declarations(record)
    # IDEN includes the native FKS statistical normalization, and therefore
    # stays outside the sector-independent colour density.
    den_lines = routine((source/'born.f').read_text(), 'sborn_splitorders')
    result += [s for s in den_lines if re.search(r'(?i)\b(?:integer\s+iden_values|data\s+iden_values)', s)]
    result += ['iden=iden_values(nfksprocess)', 'ans=0d0',
               'do i=1,%d' % record['nsqamps'], 'do j=1,%d' % pairs,
               'ans(i)=ans(i)+cf(j,link)*colour_density(j,i)', 'enddo',
               'ans(i)=ans(i)/dble(iden)', 'enddo',
               'max_val=maxval(abs(ans))', 'ans_summed=0d0',
               'amp_split_cnt=(0d0,0d0)', 'do i=1,%d' % record['nsqamps'],
               'if(.not.keep_order_cnt(qcd_pos,i))cycle',
               'ans_summed=ans_summed+ans(i)', 'do j=1,nsplitorders',
               'amp_orders(j)=GETORDPOWFROMINDEX_B(j,i)',
               'if(j.eq.qcd_pos)amp_orders(j)=amp_orders(j)+2', 'enddo',
               'if(abs(ans(i)).gt.max_val*tiny)'
               'amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,qcd_pos)=ans(i)',
               'enddo', 'if(abs(ans_summed).lt.max_val*tiny)ans_summed=0d0', 'end']
    return result


def write_metadata(root, support, record):
    # Flavours and mapping data belong to the native context even when its
    # numerical HELAS evaluator is equivalent to another context's provider.
    source = root/'SubProcesses'/record['directory']
    directory = support/('c%d' % record['context'])
    directory.mkdir(exist_ok=True)
    meta = ['subroutine mcb_metadata_%d(metadata)' % record['context'],
            'use mc_born_types', 'implicit none', 'type(BornMetadata) metadata',
            'integer i,j']
    meta += expand(source/'nexternal.inc') + expand(source/'genps.inc')
    meta += expand(source/'born_nhel.inc')
    meta += ['integer idup(nexternal-1,maxproc),mothup(2,nexternal-1,maxproc)',
             'integer icolup(2,nexternal-1,max_bcol)']
    meta += expand(source/'born_leshouche.inc')
    topology = expand(source/'born_conf.inc')
    # The legacy include is sparse: e.g. an s-channel leaves its t-channel
    # entry unset. Returning those uninitialized cells would make an immutable
    # metadata query depend on stack contents or compiler initialization flags.
    nconfigs = int(next(re.search(r'(?i)lmaxconfigsb_used\s*=\s*(\d+)', line)[1]
                        for line in topology if re.search(r'(?i)lmaxconfigsb_used\s*=', line)))
    nbranches = int(next(re.search(r'(?i)max_branchb_used\s*=\s*(\d+)', line)[1]
                        for line in topology if re.search(r'(?i)max_branchb_used\s*=', line)))
    for name, default in (('sprop','0'),('tprid','0'),('gforcebw','.false.'),('iforest','0,0')):
        indices = r'\s*IFR\s*,' if name == 'iforest' else ''
        pattern = re.compile(r'(?i)\b'+name+r'\('+indices+r'\s*(-?\d+)\s*,\s*(\d+)\s*\)')
        present = {tuple(map(int, match.groups())) for line in topology
                   for match in pattern.finditer(line) if line.lstrip().lower().startswith('data')}
        for branch in range(-nbranches,0):
            for config in range(1,nconfigs+1):
                if (branch,config) not in present:
                    target = ('(iforest(ifr,%d,%d),ifr=1,2)' if name == 'iforest' else
                              name+'(%d,%d)') % (branch,config)
                    topology.append('data %s /%s/' % (target,default))
    meta += topology + expand(source/'born_coloramps.inc')
    meta += ['metadata%born_ids=idup(:,1:iproc_born)',
             'metadata%born_mothers=mothup(:,:,1:iproc_born)',
             'allocate(metadata%configurations(0:lmaxconfigsb_used))',
             'allocate(metadata%tree(2,-max_branchb_used:-1,lmaxconfigsb_used))',
             'allocate(metadata%sprop(-max_branchb_used:-1,lmaxconfigsb_used))',
             'allocate(metadata%tprid(-max_branchb_used:-1,lmaxconfigsb_used))',
             'allocate(metadata%force_bw(-max_branchb_used:-1,lmaxconfigsb_used))',
             'metadata%born_colours=icolup', 'metadata%configurations=mapconfig',
             'metadata%tree=iforest', 'metadata%sprop=sprop', 'metadata%tprid=tprid',
             'metadata%force_bw=gforcebw',
             'metadata%colour_amplitudes=icolamp', 'end']
    if record.get('physical_fks_classes'):
        # The public singleton is the first physical PDF row; the full table
        # remains inspectable and is selected by active native sector at runtime.
        physical = ['metadata%born_ids=metadata%born_ids(:,1:1)',
                    'metadata%born_mothers=metadata%born_mothers(:,:,1:1)',
                    'allocate(metadata%%sector_born_ids(%d,%d))' %
                    (record['nexternal']-1,len(record['sector_born_pdgs'])),
                    'allocate(metadata%%sector_born_identities(%d))' % len(record['sector_born_pdgs'])]
        for sector,(pdgs,iden) in enumerate(zip(record['sector_born_pdgs'],record['sector_born_identities']),1):
            physical += ['metadata%%sector_born_ids(:,%d)=[%s]' % (sector,','.join(map(str,pdgs))),
                         'metadata%%sector_born_identities(%d)=%sd0' % (sector,iden)]
        physical += ['metadata%born_ids(:,1)=metadata%sector_born_ids(:,1)']
        meta[-1:-1] = physical
    write_fortran(directory/'metadata.f', meta)


def provider_adapter(r, source, members, cache_model_installation=False):
    n = r['nexternal']-1
    ng, nc, nh = r['ngraphs'], r['ncolor'], r['nhelicity']
    na, ns = r['namps'], r['nsqamps']
    density = bool(r.get('colour_matrices'))
    degrees = r['helicity_matrices'][0].get('amplitude_degrees')
    strong = next((index for name,kind,index in members if name == 'g' and kind == 'real'), None)
    lines = ['subroutine mcb_provider_%d(context,p,state,request,result,status)' % r['provider'],
             'use mc_born_types', 'implicit none']
    lines += expand(source/'orders.inc')
    lines += ['integer context,status', 'type(BornModelState) state',
             'type(BornRequest) request', 'type(BornResult) result',
             'double precision p(0:3,%d),ans,correlation' % n,
             'integer nfksprocess,i,slot,j', 'common/c_nfksprocess/nfksprocess',
             'logical calculatedBorn', 'common/ccalculatedBorn/calculatedBorn',
             'type(BornModelState),save::cached_state',
             # A small LRU retains the Born point while soft/collinear points
             # intervene, including across folds. A native MC cohort
             # interleaves its lanes, so each lane gets these slots; the
             # byte cap in born_cache_slots keeps the storage bounded.
             'integer,parameter::lane_slots=4',
             'type CachedBornPoint',
             'type(BornModelState) state',
             # Provider dimensions are fixed. Copying a BornResult here would
             # repeatedly allocate its buffers, including optional results.
             'double precision born_weight,squared_orders(amp_split_size)',
             'double precision diagrams(%d),flows(%d),flow_orders(%d,%d)' % (ng,nc,nc,na),
             'double complex counterterms(2,nsplitorders)',
             'double complex split_counterterms(amp_split_size,2,nsplitorders)',
             'double precision::p(0:3,%d)=0d0' % n,
             'double complex amplitudes(%d,%d)' % (ng,nh)]
    if density:
        lines += ['double precision density(%d,%d)' % (nc*(nc+1)//2,ns)]
    lines += ['integer::context=0,sector=0', 'integer(8)::age=0',
             'logical::valid=.false.', 'end type',
             'type(CachedBornPoint),allocatable,save::points(:)',
             'integer,save::active_slot=0,model_epoch=0,sized_lanes=0',
             'integer(8),save::clock=0',
             'integer born_model_epoch', 'common/c_born_model_epoch/born_model_epoch',
             'integer born_helicity_frame(2)',
             'common/c_born_helicity_frame/born_helicity_frame',
             'logical reuse_amplitudes,rebuild,scaled,model_changed',
             'double precision ratio,factors(%d)' % ng,
             'double complex saveamp(%d,%d)' % (ng,nh),
             'common/to_saveamp/saveamp',
             'double precision savemom(%d,2)' % n,
             'common/to_savemom/savemom',
             'double precision amp2(%d),jamp2(0:%d)' % (ng, nc),
             'common/to_amps/amp2,jamp2',
             'double precision amp2b(%d),jamp2b(0:%d,0:%d)' % (ng,nc,na),
             'common/to_amps_born/amp2b,jamp2b',
             'double precision wgt_hel(%d),wgt_hel_split(%d,%d)' % (nh,ns,nh),
             'common/c_born_hel/wgt_hel',
             'common/c_born_hel_split/wgt_hel_split',
             'logical learned_goodhel(%d,%d),saved_goodhel(%d)' %
             (nh,max(1,len(r['sectors'])),nh),
             'common/c_goodhel/learned_goodhel']
    if degrees and strong:
        lines += ['integer,parameter::strong_degrees(%d)=[%s]' %
                  (ng,','.join(map(str,degrees)))]
    physical = bool(r.get('physical_fks_classes'))
    if physical:
        # With flavour classes the HELAS amplitudes depend on the sector's
        # Born flavour row (BORN_FLAVOR_INDEX_D, which defaults to 1), not on
        # the sector itself: sectors of one row share them, as all sectors do
        # without flavour classes. The colour sums are rebuilt per sector.
        rows = [s.get('born_flavor_index') or 1 for s in r['sectors']]
        lines += ['integer,parameter::born_rows(%d)=[%s]' % (len(rows), ','.join(map(str, rows))),
                  'integer calculated_born_flavor',
                  'common/ccalculatedbornflavor/calculated_born_flavor']
    uniform_degree = bool(degrees and strong) and len(set(degrees)) == 1
    if uniform_degree:
        lines += ['double precision squared_factor']
    if density:
        lines += color_density_declarations(r)
    lines += expand(source/'coupl.inc')
    lines += expand(source.parents[1]/'Source'/'MODEL'/'input.inc')
    lines += ['double complex ans_cnt(2,nsplitorders),extra(2,nsplitorders)',
              'common/c_born_cnt/ans_cnt',
              'double precision amp_split_soft(amp_split_size)',
              'common/to_amp_split_soft/amp_split_soft',
              'logical split_type_used(nsplitorders)',
              'common/to_split_type_used/split_type_used',
              'logical need_color_links,need_charge_links',
              'common/c_need_links/need_color_links,need_charge_links',
              'double precision charges(%d)' % n,
              'common/c_charges_born/charges',
              'double complex amp_split_ewsud(amp_split_size)',
              'common/to_amp_split_ewsud/amp_split_ewsud',
              'double complex amp_split_ewsud_lo2(amp_split_size)',
              'common/to_amp_split_ewsud_lo2/amp_split_ewsud_lo2']
    lines += ['status=0', 'nfksprocess=request%sector',
              'born_helicity_frame=request%helicity_frame',
              'if(nfksprocess.lt.1.or.nfksprocess.gt.%d) then' % max(1,len(r['sectors'])),
              'status=2', 'return', 'endif']
    if not r['sectors']:
        # LO-only exports lack the NLO order slots and FKS tables needed by
        # the legacy correlated routines. Reject that unsupported request at
        # the API boundary instead of indexing an empty GOODHEL array or
        # stopping inside the generated order lookup.
        lines += ['if(request%colour.or.request%charge)then',
                  'status=4', 'return', 'endif']
    if r['links']:
        checks = ['((request%%m.eq.%d.and.request%%n.eq.%d).or.(request%%m.eq.%d.and.request%%n.eq.%d))' %
                  (m,n,n,m) for m,n in r['links']]
        lines += ['if(request%colour.and..not.(' + '.or.'.join(checks)+'))then',
                  'status=4','return','endif']
    else:
        lines += ['if(request%colour)then','status=4','return','endif']
    # Record mode of the prefetch: the Fortran Born evaluates
    # nothing and caches nothing. The caller gets zeros of the shapes it
    # copies.
    lines += ['if(born_recording)then',
              'call born_recorded_result(result,amp_split_size,nsplitorders,'
              'size(amp2),%d,%d)' % (nc, na),
              'status=0', 'return', 'endif']
    same_row = ('.and.born_rows(request%sector).eq.born_rows(points(active_slot)%sector)'
                '.and.context.eq.points(active_slot)%context') if physical else ''
    lines += ['model_changed=.not.born_model_state_equal(state,cached_state)',
              # Size the cache for the caller's lane count. A resize starts
              # empty; the model and helicity keys below are unaffected.
              'if(sized_lanes.ne.born_cache_lanes)then',
              'if(allocated(points))deallocate(points)',
              'allocate(points(born_cache_slots(lane_slots,storage_size(points,kind=8)/8'
              '+8*size(state%real_values,kind=8)+16*size(state%complex_values,kind=8))))',
              'sized_lanes=born_cache_lanes', 'active_slot=0', 'endif',
              'if(model_changed)then',
              'if(.not.born_helicity_state_equal(state,cached_state,model_changed))then',
              'model_epoch=model_epoch+1', 'points%valid=.false.',
              'points%age=0', 'active_slot=0', 'endif',
              'cached_state%real_values=state%real_values',
              'cached_state%configuration_epoch=state%configuration_epoch',
              'cached_state%complex_values=state%complex_values', 'endif',
              'born_model_epoch=model_epoch',
              # The active point already has the last installed model state.
              # Most correlation requests can skip the LRU and model scans.
              'slot=0', 'scaled=.false.',
              'if(.not.model_changed.and.active_slot.gt.0)then',
              'if(all(p.eq.points(active_slot)%p)' + same_row + ')slot=active_slot', 'endif',
              'if(slot.eq.0)then', 'do i=1,size(points)',
              'if(.not.points(i)%valid)cycle',
              *(['if(born_rows(request%sector).ne.born_rows(points(i)%sector))cycle',
                 'if(context.ne.points(i)%context)cycle'] if physical else []),
              'if(.not.all(p.eq.points(i)%p))cycle',
              'if(.not.born_amplitude_state_equal(state,points(i)%state))then']
    if degrees and strong:
        lines += ['if(.not.born_helicity_state_equal(state,points(i)%state,.true.))cycle',
                  'scaled=.true.']
    else:
        lines += ['cycle']
    lines += ['endif', 'slot=i', 'exit', 'enddo', 'endif',
              'reuse_amplitudes=slot.ne.0',
              'if(.not.reuse_amplitudes)slot=minloc(points%age,dim=1)',
              'rebuild=.true.', 'if(reuse_amplitudes)then',
              'rebuild=scaled.or.context.ne.points(slot)%context.or.'
              'request%sector.ne.points(slot)%sector', 'endif']
    if degrees and strong:
        lines += ['if(scaled)then',
                  'ratio=state%%real_values(%s)/points(slot)%%state%%real_values(%s)' % (strong,strong),
                  'factors=ratio**strong_degrees',
                  'if(.not.born_is_finite(ratio).or.any(.not.born_is_finite(factors)).or.'
                  'any(factors.eq.0d0))reuse_amplitudes=.false.', 'endif']
    if uniform_degree:
        # Every diagram carries the same certified power d of g, so every
        # stored bilinear (Born, squared orders, counterterms including the
        # spin-correlated one, diagrams, flows and the colour density behind
        # all links) carries g**(2d). In the same context and sector, rescale
        # these results instead of rebuilding the colour sums. The cached
        # result path below then restores the buffers and SAVEAMP.
        fields = ['born_weight', 'squared_orders', 'counterterms', 'split_counterterms',
                  'diagrams', 'flows', 'flow_orders'] + (['density'] if density else [])
        lines += ['if(scaled.and.reuse_amplitudes.and.context.eq.points(slot)%context.and.'
                  'request%sector.eq.points(slot)%sector)then',
                  'squared_factor=ratio**%d' % (2*degrees[0]),
                  'do i=1,%d' % nh,
                  'points(slot)%amplitudes(:,i)=points(slot)%amplitudes(:,i)*factors(1)',
                  'enddo']
        lines += ['points(slot)%%%s=points(slot)%%%s*squared_factor' % (f, f) for f in fields]
        lines += ['points(slot)%state%real_values=state%real_values',
                  'points(slot)%state%configuration_epoch=state%configuration_epoch',
                  'points(slot)%state%complex_values=state%complex_values',
                  'rebuild=.false.', 'active_slot=0', 'endif']
    lines += ['clock=clock+1', 'points(slot)%age=clock']
    # The model COMMONs are shared by providers inside the DSO. A certified
    # tree evaluator only reads these inputs, so an exact repeated state in
    # the same provider needs no transfer. Always reinstall after a provider
    # switch; retain unconditional transfers for custom/uncertified HELAS.
    if cache_model_installation:
        lines += ['if(model_changed.or.born_installed_provider.ne.%d)then' % r['provider']]
    lines += ['%s=state%%%s_values(%s)' % v for v in members]
    if (source.parents[1]/'Source/MODEL/flavor_couplings.f').is_file():
        # Private MODEL_OBJECT pointers must target the private model COMMONs.
        # Rebinding after transfer requires no param-card initialization.
        lines += ['call init_flv_couplings()']
    lines += ['born_installed_provider=%d' % r['provider']]
    if cache_model_installation:
        lines += ['endif']
    lines += ['split_type_used(%d)=%s' % (i, '.true.' if v else '.false.')
              for i,v in enumerate(split_types_used(r),1)]
    lines += ['need_color_links=request%colour', 'need_charge_links=request%charge',
              'charges=request%charges',
              # SBORN checks this legacy projection before reading SAVEAMP.
              # Restore it before rebuilding a different native context.
              'do j=1,%d' % n, 'savemom(j,1)=p(0,j)', 'savemom(j,2)=p(3,j)', 'enddo',
              # SBORN also drops SAVEAMP when the last row it evaluated is not
              # the requested one. The cached amplitudes installed below have
              # the requested row, whatever another lane evaluated last.
              *(['if(reuse_amplitudes)calculated_born_flavor=born_rows(request%sector)']
                if physical else []),
              'if(rebuild)then',
              'if(reuse_amplitudes)then',
              'if(active_slot.ne.slot.or.scaled)saveamp=points(slot)%amplitudes']
    if degrees and strong:
        lines += ['if(scaled)then',
                  'do i=1,%d' % nh,
                  'saveamp(:,i)=saveamp(:,i)*factors', 'enddo', 'endif']
    lines += ['endif',
              # Reuse all helicities across sectors; only spin interference
              # and the native normalization depend on the FKS configuration.
              'calculatedBorn=reuse_amplitudes', 'ans_cnt=(0d0,0d0)',
              'amp_split_cnt=(0d0,0d0)', 'call sborn(p,ans)',
              'points(slot)%born_weight=ans', 'points(slot)%squared_orders=amp_split',
              'points(slot)%counterterms=ans_cnt',
              'points(slot)%split_counterterms=amp_split_cnt',
              'points(slot)%diagrams=amp2', 'points(slot)%%flows=jamp2(1:%d)' % nc,
              'points(slot)%%flow_orders=jamp2b(1:%d,1:%d)' % (nc,na),
              'if(.not.reuse_amplitudes.or.scaled)then',
              'points(slot)%amplitudes=saveamp', 'points(slot)%p=p',
              'points(slot)%state%real_values=state%real_values',
              'points(slot)%state%configuration_epoch=state%configuration_epoch',
              'points(slot)%state%complex_values=state%complex_values', 'endif',
              'points(slot)%context=context',
              'points(slot)%sector=request%sector', 'points(slot)%valid=.true.']
    if density:
        lines += ['points(slot)%density=colour_density']
    lines += ['else', 'ans=points(slot)%born_weight',
              # Optional requests and intervening providers may have changed
              # these buffers. Restore them on hits; SBORN just filled them
              # on misses. Array assignment retains allocated output storage.
              'ans_cnt=points(slot)%counterterms',
              'amp_split=points(slot)%squared_orders',
              'amp_split_cnt=points(slot)%split_counterterms',
              'amp2=points(slot)%diagrams', 'amp2b=points(slot)%diagrams',
              'jamp2(0)=%dd0' % nc, 'jamp2(1:%d)=points(slot)%%flows' % nc,
              'jamp2b(0,0)=%dd0' % nc,
              'jamp2b(1:%d,1:%d)=points(slot)%%flow_orders' % (nc,na),
              'if(active_slot.ne.slot)saveamp=points(slot)%amplitudes']
    if density:
        lines += ['if(active_slot.ne.slot)colour_density=points(slot)%density']
    lines += ['endif',
              'result%born=ans', 'result%amplitudes=amp_split',
              'result%counterterms=ans_cnt', 'result%split_counterterms=amp_split_cnt',
              'result%diagrams=amp2', 'result%%flows=jamp2(1:%d)' % nc,
              'result%%flow_orders=jamp2b(1:%d,1:%d)' % (nc,na),
              'active_slot=slot', 'calculatedBorn=.true.',
              'if(request%helicities) then',
              'result%has_helicities=.true.',
              # The exact numerical point may have been restored after the
              # learned zero mask moved to another basis. Query helicities
              # from its complete cached amplitudes without altering that
              # mask's validity epoch or forcing a fresh HELAS evaluation.
              'saved_goodhel=learned_goodhel(:,nfksprocess)',
              'learned_goodhel(:,nfksprocess)='
              'any(points(slot)%amplitudes.ne.(0d0,0d0),dim=1)',
              'wgt_hel=0d0', 'wgt_hel_split=0d0',
              *(['call sborn_hel(p,ans,saveamp,wgt_hel_split)', 'wgt_hel=sum(wgt_hel_split,dim=1)']
                if r.get('explicit_buffers') else ['call sborn_hel(p,ans)']),
              'learned_goodhel(:,nfksprocess)=saved_goodhel',
              'result%helicities=wgt_hel', 'result%helicity_orders=wgt_hel_split', 'endif',
              'if(request%colour.or.request%charge) then',
              'result%has_soft=.true.',
              ('call sborn_sf(p,request%m,request%n,correlation,ans_cnt,amp_split_cnt,saveamp,amp_split_soft)'
               if r.get('explicit_buffers') else 'call sborn_sf(p,request%m,request%n,correlation)'),
              'result%correlation=correlation', 'result%soft=amp_split_soft',
              'result%split_counterterms=amp_split_cnt', 'endif',
              'if(request%extra.gt.0) then',
              'result%has_extra=.true.',
              'call extra_cnt(p,request%extra,extra)',
              'result%extra=extra', 'result%split_counterterms=amp_split_cnt', 'endif',
              # SBORN above initializes the provider's order selection. Keep
              # the one-helicity EW buffers separate from the summed result.
              'if(request%single_helicity.gt.0)then',
              'result%has_single_helicity=.true.',
              ('call sborn_onehel(p,request%helicity,request%single_helicity,ans,saveamp)'
               if r.get('explicit_buffers') else 'call sborn_onehel(p,request%helicity,request%single_helicity,ans)'),
              'result%single_helicity=ans',
              'result%ewsudakov=amp_split_ewsud',
              'result%ewsudakov_lo2=amp_split_ewsud_lo2', 'endif',
              'end']
    return lines


def write_api(support, records, providers, sizes, histories, model_layout=None,
              model_lines=(), model_commons=None, madmatrix=False, running=False,
              sudakovs=()):
    template = Path(__file__).resolve().parents[2]/'Template'/'NLO'/'Source'/'BornSupport'
    (support/'mc_born_types.f90').write_text((template/'mc_born_types.f90').read_text())
    fixed = model_layout['sizes']['fixed'] if model_layout else dict(real=0, complex=0)
    fixed_members = model_layout['fixed_members'] if model_layout else []
    lines = ['module mc_born_support', 'use mc_born_types', 'implicit none',
             'private', 'public :: born_query, born_evaluate, born_model_dimensions',
             'public :: born_configure_model,born_activate_model,born_model_configuration_dimensions',
             'public :: born_prefetch_begin,born_prefetch_recording,born_prefetch_dispatch,born_prefetch_report',
             'public :: born_prefetch_available',
             *(['public :: born_set_running'] if running else []),
             *(['public :: born_sudakov_tables,born_sudakov_configure'] if sudakovs else []),
             'integer(8),save :: next_configuration_epoch=0',
             'contains', 'subroutine born_model_dimensions(nreal,ncomplex)',
             'integer,intent(out)::nreal,ncomplex',
             'nreal=%d' % sizes['real'], 'ncomplex=%d' % sizes['complex'],
             'end subroutine', 'subroutine born_model_configuration_dimensions(nreal,ncomplex)',
             'integer,intent(out)::nreal,ncomplex',
             'nreal=%d' % fixed['real'], 'ncomplex=%d' % fixed['complex'],
             'end subroutine',
             'logical function born_configuration_valid(configuration)',
             'type(BornModelConfiguration),intent(in)::configuration',
             'born_configuration_valid=.false.',
             'if(.not.allocated(configuration%real_values).or..not.allocated(configuration%complex_values))return',
             'if(size(configuration%%real_values).ne.%d.or.size(configuration%%complex_values).ne.%d)return' %
             (fixed['real'], fixed['complex']),
             'born_configuration_valid=.true.', 'end function',
             'subroutine born_configure_model(configuration,status)',
             'type(BornModelConfiguration),intent(inout)::configuration',
             'integer,intent(out),optional::status',
             'if(present(status))status=BORN_INVALID_CONFIGURATION',
             'if(.not.born_configuration_valid(configuration))return',
             'next_configuration_epoch=next_configuration_epoch+1',
             'configuration%epoch=next_configuration_epoch',
             'call born_activate_model(configuration,status)', 'end subroutine',
             'subroutine born_activate_model(configuration,status)',
             'type(BornModelConfiguration),intent(in)::configuration',
             'integer,intent(out),optional::status',
             'if(present(status))status=BORN_INVALID_CONFIGURATION',
             'if(configuration%epoch.le.0.or.configuration%epoch.gt.next_configuration_epoch)return',
             'if(.not.born_configuration_valid(configuration))return',
             'if(configuration%epoch.ne.born_active_configuration_epoch)then',
             'call born_install_configuration(configuration)',
             'born_active_configuration_epoch=configuration%epoch',
             'born_installed_provider=0', 'endif',
             'if(present(status))status=BORN_OK', 'end subroutine',
             'subroutine born_install_configuration(configuration)',
             'type(BornModelConfiguration),intent(in)::configuration']
    lines += [rename(line, model_commons or {}) for line in model_lines]
    lines += ['%s=configuration%%%s_values(%s)' % member for member in fixed_members]
    lines += ['end subroutine',
             'subroutine born_query(provider,context,metadata,status,require_complete)',
             'integer,intent(in)::provider,context',
             'type(BornMetadata),intent(out)::metadata',
             'integer,intent(out)::status',
             'logical,optional,intent(in)::require_complete',
             'status=1', 'select case(context)']
    for r in records:
        lines += ['case(%d)' % r['context'],
                  'if(provider.ne.%d)return' % r['provider'],
                  'metadata%provider=provider', 'metadata%context=context']
        for key in ('nexternal','nincoming','nprocesses','ngraphs','ncolor','nhelicity','namps','nsqamps','extra'):
            lines += ['metadata%%%s=%d' % (key,r[key])]
        lines += ['metadata%%frame_map=[%s]' % ','.join(map(str,
                  r.get('frame_map', range(1, r['nexternal']))))]
        lines += ['metadata%%nsectors=%d' % max(1,len(r['sectors'])),
                  'metadata%%supports_correlations=%s' % ('.true.' if r['sectors'] else '.false.'),
                  'metadata%%nsplitorders=%d' % len(r['orders']),
                  'metadata%%namplitudes=%d' % len(r['amp_orders']),
                  'status=0',
                  'allocate(metadata%fks(4,metadata%nsectors))', 'metadata%fks=0']
        lines += ['call mcb_metadata_%d(metadata)' % r['context'],
                  'metadata%%identical_factor=%sd0' % r['born_identity'],
                  'allocate(metadata%order_names(metadata%nsplitorders))',
                  'allocate(metadata%amplitude_orders(metadata%nsplitorders,metadata%namplitudes))']
        for i, order in enumerate(r['orders'],1):
            lines += ["metadata%%order_names(%d)='%s'" % (i,order)]
        for i, powers in enumerate(r['amp_orders'],1):
            lines += ['metadata%%amplitude_orders(:,%d)=[%s]' % (i,','.join(map(str,powers)))]
        for sector in r['sectors']:
            f = sector['fks']
            lines += ['metadata%%fks(:,%d)=[%d,%d,%d,%d]' %
                      (sector['sector'], f['i'], f['j'], f['ij'], f['extra_cnt_index']+1)]
        tables = histories[r['directory']]
        lines += ['allocate(metadata%complete_histories(metadata%nsectors))',
                  'metadata%complete_histories=.true.',
                  'allocate(metadata%%histories(%d))' % sum(len(s['histories']) for s in tables)]
        index = 0
        for table in tables:
            if table['unresolved'] or table['ambiguous']:
                lines += ['metadata%%complete_histories(%d)=.false.' % table['sector']]
            for history in table['histories']:
                index += 1
                prefix = 'metadata%%histories(%d)%%' % index
                lines += [prefix+'owner_sector='+str(table['sector'])]
                for key in ('provider','context','sector','i','j','extra'):
                    lines += [prefix+key+'='+str(history[key])]
                for key in ('permutation','flavours','orders','amplitudes'):
                    lines += [prefix+key+'=['+','.join(map(str,history[key]))+']']
        lines += ['status=0']
    lines += ['end select', 'if(status.ne.0)return',
              'if(present(require_complete))then',
              'if(require_complete.and..not.all(metadata%complete_histories))status=5',
              'endif', 'end subroutine',
              'subroutine born_evaluate(provider,context,p,state,request,result,status)',
              'integer,intent(in)::provider,context', 'real(8),intent(in)::p(0:,:)',
              'type(BornModelState),intent(in)::state',
              'type(BornRequest),intent(in)::request',
              'type(BornResult),intent(inout)::result',
              'integer,intent(out)::status', 'integer::nexternal,nextra,nhelicity',
              'call born_reset_result(result)',
              'status=BORN_INVALID_CONFIGURATION',
              'if(state%configuration_epoch.le.0.or.state%configuration_epoch.ne.born_active_configuration_epoch)return',
              # The dimensions of born_query, without a BornMetadata: this is
              # called for every Born
              'status=1', 'select case(context)',
              *[line for r in records for line in
                ('case(%d)' % r['context'], 'if(provider.ne.%d)return' % r['provider'],
                 'nexternal=%d' % r['nexternal'], 'nextra=%d' % r['extra'],
                 'nhelicity=%d' % r['nhelicity'])],
              'case default', 'return', 'end select', 'status=3',
              'if(size(p,1).ne.4.or.size(p,2).ne.nexternal-1)return',
              'if(.not.allocated(state%real_values).or..not.allocated(state%complex_values))return',
              'if(size(state%%real_values).ne.%d.or.size(state%%complex_values).ne.%d)return' % (sizes['real'],sizes['complex']),
              'if(.not.allocated(request%charges))return',
              'if(size(request%charges).ne.nexternal-1)return',
              'if(request%extra.lt.0.or.request%extra.gt.nextra)return',
              'if(request%single_helicity.lt.0.or.request%single_helicity.gt.nhelicity)return',
              'if(request%single_helicity.gt.0)then',
              'if(.not.allocated(request%helicity))return',
              'if(size(request%helicity).ne.nexternal-1)return',
              'endif',
              'if(request%colour.and.request%charge)return',
              'if(request%colour.or.request%charge)then',
              'if(min(request%m,request%n).lt.1.or.max(request%m,request%n).ge.nexternal)return',
              'endif', 'status=0', 'select case(provider)']
    for pid in sorted(providers):
        lines += ['case(%d)' % pid,
                  'call mcb_provider_%d(context,p,state,request,result,status)' % pid]
    lines += ['case default', 'status=1', 'end select', 'end subroutine']
    # The prefetch of the MadMatrix NLO Born libraries (mc_born_madmatrix),
    # of the fixed-order driver and of the native MC cohorts
    # (prepare_native_borns): a cohort begins, its prefetch pass records the
    # Born requests (the providers answer nothing), one library call per
    # provider evaluates them, and the integrand finds them in the cache.
    # The C++ virtual's prefetch (mc_virtual_madmatrix, Phase 3d step 5)
    # begins and reports with the Born's: its requests are recorded after the
    # Born dispatch (the helicity of the virtual needs the Born) and evaluated
    # at the first request of the integrand.
    use = ['use mc_born_madmatrix'] if madmatrix else []
    virtual = ['use mc_virtual_madmatrix, only: mmv_begin, mmv_report'] if madmatrix else []
    lines += ['logical function born_prefetch_available()',
              'born_prefetch_available=%s' % ('.true.' if madmatrix else '.false.'),
              'end function',
              'subroutine born_prefetch_begin()', *use, *virtual,
              *(['call mmb_begin()', 'call mmv_begin()'] if madmatrix else []), 'end subroutine',
              'subroutine born_prefetch_recording(on)', 'logical,intent(in)::on',
              'born_recording=on', 'end subroutine',
              'subroutine born_prefetch_dispatch()', *use,
              'born_recording=.false.',
              *(['call mmb_dispatch()'] if madmatrix else []), 'end subroutine',
              'subroutine born_prefetch_report()', *use, *virtual,
              *(['call mmb_report()', 'call mmv_report()'] if madmatrix else []), 'end subroutine']
    if running:
        # The constants of the evolution of the running Borns' parameters
        # (mc_born_running_constants of the P directories)
        lines += ['subroutine born_set_running(flavours,g0)', *use,
                  'double precision,intent(in)::flavours,g0(:)',
                  'call mmb_set_running(flavours,g0)', 'end subroutine']
    if sudakovs:
        # The EW Sudakov amplitudes of an mg7 output: what
        # ewsudakov_madmatrix.f tells their slots before the first request
        slot = ['integer::slot', 'select case(provider)',
                *[line for pid, sudakov in sudakovs
                  for line in ('case(%d)' % pid, 'slot=%d' % sudakov['slot'])],
                'case default', 'error stop "MG7 NLO Born: no EW Sudakov amplitudes"',
                'end select']
        lines += ['subroutine born_sudakov_tables(provider,epoch,e,helicities,interferences)', *use,
                  'integer,intent(in)::provider', 'integer(8),intent(in)::epoch',
                  'real(8),intent(in)::e',
                  'integer,allocatable,intent(out)::helicities(:,:),interferences(:,:)',
                  'integer::nlegs,nhelicity,ninterference', *slot,
                  'if(.not.mmb_ready(slot,epoch,e))error stop "MG7 NLO Born: no EW Sudakov amplitudes"',
                  'call mmb_sudakov_size(slot,nlegs,nhelicity,ninterference)',
                  'allocate(helicities(nlegs,nhelicity),interferences(6,ninterference))',
                  'call mmb_sudakov_tables(slot,helicities,interferences)', 'end subroutine',
                  'subroutine born_sudakov_configure(provider,direction,nsums,term_block,'
                  'term_sum,coefficient)', *use,
                  'integer,intent(in)::provider,nsums,term_block(:),term_sum(:)',
                  'real(8),intent(in)::direction(:),coefficient(:)', *slot,
                  'call mmb_sudakov_configure(slot,direction,nsums,term_block,term_sum,'
                  'coefficient)', 'end subroutine']
    lines += ['end module']
    (support/'mc_born_support.f90').write_text('\n'.join(lines)+'\n')


def write_model_revision_hook(root):
    """Record completed cold model updates without a BornSupport dependency."""
    path = root/'Source/MODEL/couplings.f'
    source = path.read_text()
    if re.search(r'(?i)subroutine\s+mc_born_model_changed\b', source):
        return
    coup = re.search(r'(?im)^ {6}subroutine\s+coup\s*\([^)]*\)[^\n]*$', source)
    completed = re.search(r'(?im)^ {6}return\s*$', source[coup.end():]) if coup else None
    if completed is None:
        raise MadGraph5Error('Cannot locate the completed COUP model update')
    offset = coup.end()+completed.start()
    source = source[:offset]+'      call mc_born_model_changed()\n'+source[offset:]
    result = ['subroutine mc_born_model_revision_value(value,changed)',
               'implicit none', 'integer(8) value', 'logical changed',
               'integer(8),save::revision=0',
               'if(changed)revision=revision+1', 'value=revision', 'end',
               'subroutine mc_born_model_changed()', 'implicit none',
               'integer(8) ignored',
               'call mc_born_model_revision_value(ignored,.true.)', 'end',
               'integer(8) function mc_born_model_revision()', 'implicit none',
               'call mc_born_model_revision_value(mc_born_model_revision,.false.)', 'end']
    path.write_text(source.rstrip()+'\n\n'+'\n'.join('      '+line for line in result)+'\n')


def explicit_onehel_calls(source):
    """Route only five-argument calls returning saved amplitudes."""
    from madgraph.iolibs.model_state import _arguments, _paren_end
    calls = list(re.finditer(r'(?i)\bcall\s+(sborn_onehel)\s*\(', source))
    for call in reversed(calls):
        opening = source.index('(', call.start())
        closing = _paren_end(source, opening)
        arguments = _arguments(source[opening+1:closing])
        if len(arguments) == 5:
            source = source[:call.start()]+'call sborn_onehel_amp'+source[call.end(1):]
    return source


def provider_helicity_sampler(lines, r, directory):
    """Make PickHelicityMC read the helicity weights of the provider's sborn_hel.

    The buffered Born now comes from the provider and returns no saved
    amplitudes, so PickHelicityMC calls sborn_hel(p,ans) and reads
    COMMON/C_BORN_HEL_SPLIT/ (as on main). The common block is declared by
    sborn_hel as helicity_orders(nsqamps,nhelicity); stop if the sampler's
    WGT_HEL has another shape or if the sampler no longer has the expected
    call, rather than leave WGT_HEL uninitialised. The remaining
    four-argument calls keep the saved-amplitude kernel sborn_hel_buffered.
    """
    if not any(re.match(r'(?i)\s*subroutine\s+pickhelicitymc\b', line) for line in lines):
        return lines
    sampler, replaced, shared, drawn = [], 0, 0, 0
    for line in lines:
        if re.match(r'(?i)\s*call\s+sborn_hel\(\s*p\s*,\s*born_wgt_recomp_direct\s*,'
                    r'\s*loc_saveamp\s*,\s*wgt_hel\s*\)\s*$', line):
            line = 'call sborn_hel(p,born_wgt_recomp_direct)'
            replaced += 1
        # The virtual's pick takes the uniform its fixed-order draw drew
        # (mint_module fo_virtual_uniform, Phase 3d step 5); ran2() otherwise
        if re.match(r'(?i)\s*target\s*=\s*ran2\(\s*\)\s*$', line):
            line = 'target=virtual_helicity_uniform()'
            drawn += 1
        sampler.append(line)
        if re.match(r'(?i)\s*double\s+precision\s+wgt_hel\s*\(\s*nsqampso\s*,\s*max_bhel\s*\)\s*$',
                    line):
            sampler.append('common/c_born_hel_split/wgt_hel')
            sampler.append('double precision virtual_helicity_uniform')
            sampler.append('external virtual_helicity_uniform')
            shared += 1
    if (replaced, shared, drawn) != (1, 1, 1):
        raise MadGraph5Error('PickHelicityMC in %s no longer has the expected helicity-weight '
                             'call, declaration and draw (%d calls, %d declarations, %d draws)'
                             % (directory, replaced, shared, drawn))
    nsqampso = re.findall(r'(?i)parameter\s*\(\s*nsqampso\s*=\s*(\d+)\s*\)', '\n'.join(sampler))
    max_bhel = re.findall(r'(?i)parameter\s*\(\s*max_bhel\s*=\s*(\d+)\s*\)',
                          (directory/'born_nhel.inc').read_text())
    if [int(x) for x in nsqampso] != [r['nsqamps']] or \
       [int(x) for x in max_bhel] != [r['nhelicity']]:
        raise MadGraph5Error('PickHelicityMC in %s: WGT_HEL(%s,%s) does not match the provider '
                             'helicity weights (%d,%d)' % (directory, nsqampso, max_bhel,
                                                           r['nsqamps'], r['nhelicity']))
    return [re.sub(r'(?i)\bcall sborn_hel\((?=[^)]*,[^)]*,[^)]*,)', 'call sborn_hel_buffered(', line)
            for line in sampler]


#: The Fortran Born of a P directory (export_fks.generate_born_fks_files),
#: which an mg7 output does not keep (write_wrappers)
FORTRAN_BORN_FILES = ('born.f', 'born_hel.f', 'sborn_sf.f', 'extra_cnt_wrapper.f',
                      'b_sf_[0-9][0-9][0-9].f', 'born_cnt_*.f')


def write_wrappers(root, r, members, model_layout=None, full_model=None, staged=None,
                   running=None):
    """born_support.f (the request and model-state glue of the P directory)
    and the facades of the native Born: sborn, sborn_onehel, sborn_hel,
    sborn_sf, extra_cnt, with PickHelicityMC and the Born order queries.

    A Fortran output writes the facades into born.f, born_hel.f, sborn_sf.f
    and extra_cnt_wrapper.f, after the explicit-buffer Fortran Born that
    they keep. An mg7 output (staged: the provider's PickHelicityMC and order
    queries, from write_madmatrix_provider) has no Fortran Born: the facades
    go into born_facades.f, and the Fortran Born files are removed.

    running: the param_card blocks of the running Borns of an mg7 output and
    their scales (madmatrix_running_blocks). Their g' (GOTHER, of the
    couplings module) is the model member gother, and
    mc_born_running_constants gives the Born libraries the constants of the
    evolution at each new model configuration."""
    directory = root/'SubProcesses'/r['directory']
    mg7 = staged is not None
    # g' of the running Borns, a module variable
    use_gother = ['use couplings, only: gother'] if running else []
    # Keep the explicit-buffer executable routines beside the native scalar
    # facade. Fixed-order and standalone vector callers still use this API.
    original_born = (list(statements((directory/'born.f').read_text()))
                     if (directory/'born.f').exists() and not mg7 else [])
    for name in ('sborn', 'sqsoindexb', 'sqsoindexb_from_orders',
                 'getordpowfromindex_b', 'get_nsqso_b'):
        original_born = without_routine(original_born, name)
    original_born = [re.sub(r'(?i)\bsborn_onehel\b', 'sborn_onehel_amp', line)
                     for line in original_born]
    original_sf = ([re.sub(r'(?i)\bsborn_sf\b', 'sborn_sf_amp', line)
                    for line in statements((directory/'sborn_sf.f').read_text())]
                   if (directory/'sborn_sf.f').exists() and not mg7 else [])
    original_hel = (list(statements((directory/'born_hel.f').read_text()))
                    if (directory/'born_hel.f').exists() and not mg7 else [])
    original_hel = without_routine(original_hel, 'pickhelicitymc')
    original_hel = [re.sub(r'(?i)\bsborn_hel\b', 'sborn_hel_buffered', line)
                    for line in original_hel]
    for name in ('ewsudakov_wrapper.f', 'numder_born.f'):
        sudakov = directory/name
        if sudakov.is_file() and not mg7:
            # These callers use the explicit saved-amplitude kernel. The
            # four-argument native facade returns only scalar/common results.
            sudakov.write_text(explicit_onehel_calls(sudakov.read_text()))
    standalone = directory/'check_sa_fks.f'
    if standalone.is_file():
        # Born-only standalone output is trimmed before this finalizer and
        # retains the original eight-argument API. Outputs using BornSupport
        # query the native facade, whose COMMON outputs are filled by it.
        standalone.write_text(re.sub(
            r'(?i)CALL SBORN_SF\(P,MBASE\(ILINK\),NBASE\(ILINK\),WGT,ANS_CNT,\s*'
            r'[$&]\s*AMP_SPLIT_CNT,GLOBAL_SAVEAMP,AMP_SPLIT_SOFT\)',
            'CALL SBORN_SF(P,MBASE(ILINK),NBASE(ILINK),WGT)', standalone.read_text()))
    fixed_members = model_layout['fixed_members'] if model_layout else []
    fixed_sizes = model_layout['sizes']['fixed'] if model_layout else dict(real=0, complex=0)
    lines = ['subroutine mc_born_local(p,request,result)',
             'use mc_born_support', 'use mc_born_types', 'implicit none',
             "include 'nexternal.inc'",
             "include 'timing_variables.inc'",
             'double precision p(0:3,nexternal-1)',
             'type(BornRequest) request', 'type(BornResult) result',
             'type(BornModelState),save::state', 'integer status,nfksprocess',
             'common/c_nfksprocess/nfksprocess',
             'double precision charges(nexternal-1)', 'common/c_charges_born/charges',
             ]
    lines += ['if(timing_sampled)call timing_enter(timing_born)',
              'call mc_capture_model_state(state)']
    lines += ['request%sector=nfksprocess', 'request%charges=charges',
              'request%helicity_frame=born_active_helicity_frame',
              'call born_evaluate(%d,%d,p,state,request,result,status)' % (r['provider'],r['context']),
              'if(status.ne.0)then', "write(*,*)'Born support evaluation failed',status", 'stop 1',
              'endif', 'if(timing_sampled)call timing_leave(timing_born)', 'end']
    capture = ['subroutine mc_capture_model_state(state)',
               'use mc_born_support','use mc_born_types',*use_gother,'implicit none',
               "include 'coupl.inc'",'type(BornModelState) state','integer nr,nc']
    capture += expand(root/'Source'/'MODEL'/'input.inc')
    size = ['call born_model_dimensions(nr,nc)', 'call born_resize_model_state(state,nr,nc)']
    if mg7:
        # the sizes are those of the output: once per state is enough
        size = ['if(.not.allocated(state%complex_values))then', *size, 'endif']
    capture += ['call mc_prepare_model_configuration(state%configuration_epoch)', *size]
    capture += ['state%%%s_values(%s)=%s' % (kind,index,name) for name,kind,index in members]
    # The compact Born key remains the hot path. The full caller snapshot is
    # touched only at a native suspension boundary. Put the active registered
    # configuration beside the generated caller so restoring an older point
    # can reactivate the exact private Born configuration and epoch.
    config_module = (['module mc_caller_configuration',
                      'use mc_born_types, only: BornModelConfiguration', 'implicit none',
                      'type(BornModelConfiguration),save::configuration',
                      'integer(8),save::saved_revision=-1', 'end module'] if full_model else [])
    config_import = ['use mc_caller_configuration'] if full_model else []
    config_local = ([] if full_model else ['integer(8),save::saved_revision=-1',
                                          'type(BornModelConfiguration),save::configuration'])
    prepare = ['subroutine mc_prepare_model_configuration(epoch)',
               'use mc_born_support', 'use mc_born_types', *config_import, 'implicit none',
               "include 'coupl.inc'", *expand(root/'Source/MODEL/input.inc'),
               'integer(8) epoch,current_revision,mc_born_model_revision',
               'external mc_born_model_revision',
               *config_local, 'type(BornModelConfiguration),save::candidate',
               'integer status', 'logical same_configuration',
               'current_revision=mc_born_model_revision()',
               'if(saved_revision.ne.current_revision.or.configuration%epoch.eq.0)then',
               'if(.not.allocated(candidate%%real_values))allocate(candidate%%real_values(%d))' % fixed_sizes['real'],
               'if(.not.allocated(candidate%%complex_values))allocate(candidate%%complex_values(%d))' % fixed_sizes['complex']]
    prepare += ['candidate%%%s_values(%s)=%s' % (kind,index,name)
                for name,kind,index in fixed_members]
    # A completed COUP may update only unused parameters or dynamic inputs.
    # Compare the used fixed snapshot only at that explicit cold boundary.
    prepare += ['same_configuration=.false.', 'if(configuration%epoch.gt.0)then',
                'same_configuration=all(candidate%real_values.eq.configuration%real_values).and.'
                'all(candidate%complex_values.eq.configuration%complex_values)',
                'endif', 'if(.not.same_configuration)then',
                'configuration%real_values=candidate%real_values',
                'configuration%complex_values=candidate%complex_values',
                'call born_configure_model(configuration,status)',
                'if(status.ne.0)stop "Invalid native Born model configuration"',
                'endif', 'saved_revision=current_revision',
                *(['call mc_born_running_constants()'] if running else []), 'endif',
                'if(configuration%epoch.ne.born_active_configuration_epoch)then',
                'call born_activate_model(configuration,status)',
                'if(status.ne.0)stop "Cannot reactivate native Born model configuration"',
                'endif', 'epoch=configuration%epoch', 'end']
    full_transfer = []
    if full_model:
        all_members, sizes = full_model
        common_declarations = ['use mc_born_support', 'use mc_born_types', *config_import,
                               *use_gother, 'implicit none', "include 'coupl.inc'",
                               *expand(root/'Source/MODEL/input.inc')]
        live_model_bytes = 8 * (sizes['real'] + fixed_sizes['real']) + 16 * (sizes['complex'] + fixed_sizes['complex'])
        full_transfer = ['integer(8) function mc_live_model_bytes()', 'implicit none',
                         'mc_live_model_bytes=%d_8' % live_model_bytes, 'end',
                         'subroutine mc_park_full_model(state)', *common_declarations,
                         'type(BornLiveModel),intent(inout)::state', 'integer(8) epoch',
                         'call mc_prepare_model_configuration(epoch)',
                         'if(state%configuration%epoch.ne.epoch)state%configuration=configuration',
                         'state%helicity_frame=born_active_helicity_frame']
        for kind in ('real', 'complex'):
            full_transfer.append('if(.not.allocated(state%%%s_values))allocate(state%%%s_values(%d))' %
                                 (kind, kind, sizes[kind]))
        full_transfer += ['state%%%s_values(%s)=%s' % (kind,index,name) for name,kind,index in all_members]
        full_transfer += ['end', 'subroutine mc_activate_full_model(state)', *common_declarations,
                          'type(BornLiveModel),intent(in)::state', 'integer status',
                          'integer(8),external::mc_born_model_revision',
                          'if(state%configuration%epoch.le.0)error stop "Missing native caller model"']
        full_transfer += ['%s=state%%%s_values(%s)' % (name,kind,index) for name,kind,index in all_members]
        full_transfer += ['if(configuration%epoch.ne.state%configuration%epoch)configuration=state%configuration',
                          'saved_revision=mc_born_model_revision()', 'call born_activate_model(configuration,status)',
                          'if(status.ne.BORN_OK)error stop "Invalid restored native model configuration"',
                          'born_active_helicity_frame=state%helicity_frame', 'end']
    # The constants of the evolution of the running Borns' parameters, as
    # the model computes them (C_RUNNING_*) and the NLO reals take them
    # (nlo_real_running.f): nf of beta0, and g at the scale of each block
    constants = (['subroutine mc_born_running_constants()',
                  'use mc_born_support, only: born_set_running', 'implicit none',
                  "include 'cuts.inc'", *expand(root/'Source/MODEL/input.inc'),
                  'double precision pi', 'parameter (pi=3.141592653589793d0)',
                  'double precision alphas', 'external alphas',
                  'call born_set_running(dble(maxjetflavor),[%s])'
                  % ','.join('sqrt(4d0*pi*alphas(%s))' % scale for scale in running.values()),
                  'end'] if running else [])
    write_fortran(directory/'born_support.f',
                  config_module+lines+capture+['end']+prepare+full_transfer+constants)
    declarations = ['use mc_born_types', 'implicit none', "include 'nexternal.inc'",
                    "include 'orders.inc'", 'double precision p(0:3,nexternal-1),ans',
                    'type(BornRequest),save::request', 'type(BornResult),save::result']
    # In an mg7 output, sborn and the colour links of sborn_sf read the cache
    # entry of their point directly (madmatrix_provider): most requests repeat
    # a Born already evaluated, and a request and its result cost more than
    # they read.
    state = ['type(BornModelState),save::state', 'integer status,nfksprocess',
             'common/c_nfksprocess/nfksprocess', "include 'timing_variables.inc'"]
    enter = ['if(timing_sampled)call timing_enter(timing_born)',
             'call mc_capture_model_state(state)']
    leave = ['if(status.ne.0)then', "write(*,*)'Born support evaluation failed',status", 'stop 1',
             'endif', 'if(timing_sampled)call timing_leave(timing_born)']
    commons = ['double precision amp2(%d),jamp2(0:%d)' % (r['ngraphs'],r['ncolor']),
               'common/to_amps/amp2,jamp2', 'double complex ans_cnt(2,nsplitorders)',
               'common/c_born_cnt/ans_cnt', 'double precision wgt_ME_born,wgt_ME_real',
               'common/c_wgt_ME_tree/wgt_ME_born,wgt_ME_real']
    if mg7:
        lines = ['subroutine sborn(p,ans)']+declarations[:-2]+commons+state+enter+[
            'call mcb_direct_born_%d(p,nfksprocess,state,ans,amp_split,amp_split_cnt,ans_cnt,'
            'amp2,jamp2(1),status)' % r['provider'], *leave,
            'wgt_ME_born=ans', 'jamp2(0)=%dd0' % r['ncolor'], 'end']
    else:
        lines = ['subroutine sborn(p,ans)']+declarations+commons+[
            'call mc_born_local(p,request,result)', 'ans=result%born',
            'wgt_ME_born=ans', 'amp_split=result%amplitudes',
            'amp_split_cnt=result%split_counterterms', 'ans_cnt=result%counterterms',
            'amp2=result%diagrams', 'jamp2(0)=%dd0' % r['ncolor'],
            'jamp2(1:%d)=result%%flows' % r['ncolor'], 'end']
    lines += ['subroutine sborn_onehel(p,nhel,hell,ans)']+declarations+[
        'integer nhel(nexternal-1),hell',
        'double complex amp_split_ewsud(amp_split_size)',
        'common/to_amp_split_ewsud/amp_split_ewsud',
        'double complex amp_split_ewsud_lo2(amp_split_size)',
        'common/to_amp_split_ewsud_lo2/amp_split_ewsud_lo2',
        'request%single_helicity=hell', 'request%helicity=nhel',
        'call mc_born_local(p,request,result)', 'ans=result%single_helicity',
        'amp_split_ewsud=result%ewsudakov',
        'amp_split_ewsud_lo2=result%ewsudakov_lo2', 'end']
    if mg7:
        # The explicit-buffer Born of the Fortran output (sborn_amp), which
        # the virtual's frame wrapper (binothlha_frame) and the EW Sudakov
        # driver of the standalone (ewsudakov_f77) call: the provider's Born,
        # without per-helicity amplitudes
        lines += ['subroutine sborn_amp(p,amp2,jamp2,ret_amp_split,'
                  'ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp)',
                  'implicit none', "include 'nexternal.inc'", "include 'genps.inc'",
                  "include 'orders.inc'", "include 'born_nhel.inc'",
                  'double precision p(0:3,nexternal-1),ans_summed',
                  'double precision amp2(ngraphs),jamp2(0:ncolor)',
                  'double precision ret_amp_split(amp_split_size)',
                  'double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)',
                  'double complex ans_cnt(2,nsplitorders)',
                  'double complex ret_saveamp(ngraphs,max_bhel)',
                  'double precision provider_amp2(ngraphs),provider_jamp2(0:ncolor)',
                  'common/to_amps/provider_amp2,provider_jamp2',
                  'double complex provider_ans_cnt(2,nsplitorders)',
                  'common/c_born_cnt/provider_ans_cnt',
                  'call sborn(p,ans_summed)',
                  'amp2=provider_amp2', 'jamp2=provider_jamp2',
                  'ret_amp_split=amp_split', 'ret_amp_split_cnt=amp_split_cnt',
                  'ans_cnt=provider_ans_cnt', 'ret_saveamp=(0d0,0d0)', 'end']
        lines += staged['queries']
    else:
        lines += list(statements((root/'Source/BornSupport'/('p%d' % r['provider'])/
                                  'order_queries.f').read_text()))
    facades = list(lines)
    if not mg7:
        write_fortran(directory/'born.f', lines+original_born)
    lines = ['subroutine sborn_hel(p,ans)']+declarations+[
        'double precision helicities(%d)' % r['nhelicity'],
        'common/c_born_hel/helicities',
        'double precision helicity_orders(%d,%d)' % (r['nsqamps'],r['nhelicity']),
        'common/c_born_hel_split/helicity_orders',
        'request%helicities=.true.', 'call mc_born_local(p,request,result)',
        'helicities=result%helicities', 'helicity_orders=result%helicity_orders',
        'ans=sum(helicities)', 'end']
    if mg7:
        lines += staged['sampler']
    else:
        lines += list(statements((root/'Source/BornSupport'/('p%d' % r['provider'])/
                                  'helicity_sampler.f').read_text()))
    lines = provider_helicity_sampler(lines, r, directory)
    facades += lines
    if not mg7:
        write_fortran(directory/'born_hel.f', lines+original_hel)
    lines = ['subroutine sborn_sf(p,m,n,ans)']+declarations+[
        'integer m,n', 'logical need_color_links,need_charge_links',
        'common/c_need_links/need_color_links,need_charge_links',
        'double precision amp_split_soft(amp_split_size)',
        'common/to_amp_split_soft/amp_split_soft',
        *([*state, 'if(need_color_links.and..not.need_charge_links)then', *enter,
           'call mcb_direct_link_%d(p,nfksprocess,state,m,n,ans,amp_split_soft,amp_split_cnt,'
           'status)' % r['provider'], *leave, 'return', 'endif'] if mg7 else []),
        'request%colour=need_color_links', 'request%charge=need_charge_links',
        'request%m=m', 'request%n=n', 'call mc_born_local(p,request,result)',
        'ans=result%correlation', 'amp_split_soft=result%soft',
        'amp_split_cnt=result%split_counterterms', 'end']
    # The buffered path's links come from the provider's helicity-summed
    # colour density (one contraction per link), not from per-link sums over
    # saved helicity amplitudes.
    if mg7 or any(re.match(r'(?i)\s*subroutine\s+sborn_sf_store\b', line)
                  for line in original_sf):
        original_sf = without_routine(original_sf, 'sborn_sf_store') + [
            'subroutine sborn_sf_store(p_born,m,n,wgt,ans_cnt,ret_amp_split_cnt,'
            'loc_saveamp,amp_split_soft)',
            'implicit none', "include 'nexternal.inc'", "include 'genps.inc'",
            "include 'born_nhel.inc'", "include 'orders.inc'",
            'integer m,n', 'double precision p_born(0:3,nexternal-1),wgt',
            'double complex ans_cnt(2,nsplitorders)',
            'double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)',
            'double complex loc_saveamp(ngraphs,max_bhel)',
            'double precision amp_split_soft(amp_split_size)',
            'double precision provider_soft(amp_split_size)',
            'common/to_amp_split_soft/provider_soft',
            'call sborn_sf_frame(p_born,m,n,wgt)',
            'amp_split_soft=provider_soft', 'end']
    facades += lines+(original_sf if mg7 else [])
    if not mg7:
        write_fortran(directory/'sborn_sf.f', lines+original_sf)
    # The extra-counterterm metadata functions remain local compatibility
    # queries, but the matrix-element implementation is in the provider.
    extra_path = directory/'extra_cnt_wrapper.f'
    extra = extra_path.read_text()
    extra_declarations = [line.replace('),ans', ')') for line in declarations]
    body = ['subroutine extra_cnt(p,icnt,cnts)']+extra_declarations+[
        'integer icnt', 'double complex cnts(2,nsplitorders)',
        'cnts=(0d0,0d0)', 'if(icnt.le.0)return', 'request%extra=icnt',
        'call mc_born_local(p,request,result)', 'cnts=result%extra',
        'amp_split_cnt=result%split_counterterms', 'end']
    for name in ('get_extra_cnt_color','get_extra_cnt_pdg','get_extra_cnt_charge'):
        body += routine(extra, name)
    if not mg7:
        write_fortran(extra_path, body)
        # b_sf and born_cnt remain executable dependencies of explicit buffers.
        return
    write_fortran(directory/'born_facades.f', facades+body)
    for pattern in FORTRAN_BORN_FILES:
        for path in directory.glob(pattern):
            path.unlink()


# The loader modules of an mg7 output's BornSupport (Template/NLO/Source/BornSupport)
MADMATRIX_SOURCES = ('mc_born_madmatrix.f90', 'mc_virtual_madmatrix.f90')


def write_build(root, support, providers, model_commons, records, madmatrix=False):
    """The build of libmc_born_support. madmatrix: an mg7 output, whose
    providers are adapters of MadMatrix NLO Born libraries, without HELAS
    or model routines; a Fortran output's providers are private copies of
    the Born with the HELAS and model functions they call (deps/)."""
    template = Path(__file__).resolve().parents[2]/'Template'/'NLO'/'Source'/'BornSupport'
    for name in ('makefile', 'exports.map', 'exports.list'):
        (support/name).write_text((template/name).read_text())
    # Only HELAS and model functions are needed. Couplings are transferred, never
    # initialized by opening a param card relative to the process working dir.
    deps = support/'deps'
    if madmatrix:
        shutil.rmtree(deps, ignore_errors=True)
    else:
        deps.mkdir(exist_ok=True)
    dep_objects = []
    rules = []
    modules, module_uses = {}, {}
    script = ('import re, sys\nfrom pathlib import Path\nMadGraph5Error=RuntimeError\n\n'+
              '\n\n'.join(inspect.getsource(f) for f in (statements,expand,rename,write_fortran))+
              '\nnames='+repr(model_commons)+'\n'+
              'write_fortran(sys.argv[2], [rename(line,names) for line in expand(sys.argv[1])])\n')
    (support/'refresh_dependency.py').write_text(script)
    for kind, paths in ([] if madmatrix else
                        [('helas', sorted((root/'Source'/'DHELAS').glob('*.f'))),
                         ('model', [root/'Source'/'MODEL'/'model_functions.f',
                                    root/'Source'/'MODEL'/'flavor_couplings.f'])]):
        for path in paths:
            if not path.exists():
                continue
            name = kind+'_'+path.name
            write_fortran(deps/name, [rename(line, model_commons) for line in expand(path)])
            obj = 'deps/'+Path(name).stem+'.o'
            dep_objects.append(obj)
            module_uses[obj] = list(statements((deps/name).read_text()))
            inputs = sorted(os.path.relpath(p,support) for p in include_dependencies(path))
            rules += ['deps/%s: refresh_dependency.py %s' % (name,' '.join(inputs)),
                      '\t$(PYTHON) refresh_dependency.py %s $@' % os.path.relpath(path,support)]
    # Model functions can be provided in a user file as well.
    # rw_para, couplings and param readers are intentionally not DSO dependencies.
    objects = ['p%d/%s.o' % (pid, name) for pid in sorted(providers)
               for name in (('adapter',) if madmatrix else ('matrix', 'adapter'))]
    objects += ['c%d/metadata.o' % r['context'] for r in records]
    # MG7 HELAS carries type(aloha) wavefunctions. Its module is defined in
    # aloha_functions.f; every generated HELAS/provider using it must wait
    # for that object, including in a parallel BornSupport build.
    for obj, lines in module_uses.items():
        for line in lines:
            match = re.match(r'(?i)\s*module\s+(?!procedure\b)(\w+)', line)
            if match:
                modules[match[1].lower()] = obj
    if madmatrix:
        # The adapters of the providers with a MadMatrix NLO Born library
        # use the loader module of Template/NLO/Source/BornSupport, and
        # the P directories with a C++ virtual (virtual_madmatrix.f) that of
        # the virtual, which shares it.
        for name in MADMATRIX_SOURCES:
            (support/name).write_text((template/name).read_text())
        modules['mc_born_madmatrix'] = 'mc_born_madmatrix.o'
    else:
        for name in MADMATRIX_SOURCES:
            (support/name).unlink(missing_ok=True)
    for obj in objects:
        module_uses[obj] = list(statements((support/Path(obj).with_suffix('.f')).read_text()))
    for obj, lines in module_uses.items():
        required = set()
        for line in lines:
            match = re.match(r'(?i)\s*use\s+(\w+)', line)
            if match and match[1].lower() in modules:
                required.add(modules[match[1].lower()])
        required.discard(obj)
        if required:
            rules.append('%s: %s' % (obj, ' '.join(sorted(required))))
    (support/'providers.mk').write_text('PROVIDER_OBJECTS = '+' '.join(objects)+'\n'+
        'DEPENDENCY_OBJECTS = '+' '.join(dep_objects)+'\n'+
        ('MADMATRIX_OBJECTS = mc_born_madmatrix.o mc_virtual_madmatrix.o\n'
         'mc_virtual_madmatrix.o: mc_born_madmatrix.o\n' if madmatrix else '')+
        '\n'.join(rules)+'\n')
