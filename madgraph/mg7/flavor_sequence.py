################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The flavours of an [amplicol] subprocess as step sequences, for the
sequential flavour sampler ms.DiscreteFlavorSequence (madnis.flavor_sampler =
"sequence").

Each flavour (an entry of the subprocess, in resolved_flavors() order) maps to
one path of labelled steps, padded to a common depth S:

  I    the ordered initial pair (a, b), in first-seen order (as flavor_levels)
  L    the number of quark lines, half the colour-triplet legs
  C    the content: final quark and antiquark counts of the flavour classes A
       (that of beam a), B (that of beam b, if different) and the new final
       flavours N1, N2, ... (ordered by multiplicity, ties by first slot)
  P    for each class A, B, N1, ... its quark slots, then its antiquark
       slots, in increasing order: the final slot of each triplet leg
  R    the rank of the entry among those that share all of the above
       (identical-flavour duplicates, union splits, colour-neutral legs); the
       sampler draws it from the constant weights, it is not learned
  PAD  a single-option step

The colour flow is not a step: it follows from the slots and the channel
order. Colour-neutral legs do not enter C or P. The weight of a flavour is the
factor of its prior the parton densities do not give, as in flavor_levels().
"""

from __future__ import annotations

import collections
import math

STEP_I, STEP_L, STEP_C, STEP_P, STEP_R, STEP_PAD = range(6)
# colour type of a leg read all-outgoing: other, source (3), sink (-3), octet
TYPE_OTHER, TYPE_SOURCE, TYPE_SINK, TYPE_OCTET = range(4)
CLASS_A, CLASS_B, CLASS_N = range(3)


class UnsupportedFlavorSequence(ValueError):
    """The subprocess has legs the step sequence does not describe."""


def leg_roles(row, incoming_count, pdg_color_types):
    """The colour representation of each leg read all-outgoing: 3, -3, 8 or 1."""
    roles = []
    for i, pdg in enumerate(row):
        role = pdg_color_types.get(str(pdg), pdg_color_types.get(pdg))
        if role is None or abs(role) not in (1, 3, 8):
            raise UnsupportedFlavorSequence(
                f"leg {pdg} has colour representation {role}")
        if i < incoming_count and abs(role) == 3:
            role = -role
        roles.append(role)
    return roles


def role_type(role):
    return {3: TYPE_SOURCE, -3: TYPE_SINK, 8: TYPE_OCTET}.get(role, TYPE_OTHER)


def flavor_weight(flavor):
    """Prior factor the parton densities do not give, as flavor_levels()."""
    factor = flavor.get("prior_factor", flavor.get("factor", len(flavor["options"])))
    return factor * (2.0 if flavor["mirror"] else 1.0)


def flavor_path(flavor, incoming_count, pdg_color_types):
    """(I key, L, C token, [(slot, type code, anchor)]) of one flavour, the
    pointers in sampling order; type code 1 + antiquark + 2 class."""
    row = flavor["options"][0]
    roles = leg_roles(row, incoming_count, pdg_color_types)
    triplets = sum(1 for role in roles if abs(role) == 3)
    if triplets % 2:
        raise UnsupportedFlavorSequence(f"odd number of colour triplets in {row}")
    lines = triplets // 2
    a, b = row[0], row[1]
    flav_a = abs(a) if abs(roles[0]) == 3 else None
    flav_b = abs(b) if abs(roles[1]) == 3 and abs(b) != flav_a else None
    final = row[incoming_count:]
    final_roles = roles[incoming_count:]
    # per class: quark (source) and antiquark (sink) slots
    slots = collections.defaultdict(lambda: ([], []))
    for k, (pdg, role) in enumerate(zip(final, final_roles)):
        if abs(role) != 3:
            continue
        slots[abs(pdg)][0 if role == 3 else 1].append(k)
    new = [f for f in slots if f not in (flav_a, flav_b)]

    def new_key(f):
        quarks, antiquarks = slots[f]
        first = quarks[0] if quarks else len(final) + antiquarks[0]
        return (-len(quarks), -len(antiquarks), first)

    new.sort(key=new_key)
    counts = lambda f: tuple(len(s) for s in slots[f]) if f in slots else (0, 0)
    token = (counts(flav_a), counts(flav_b), tuple(counts(f) for f in new))
    pointers = []
    for kind, flav in [(CLASS_A, flav_a), (CLASS_B, flav_b)] + [
            (CLASS_N, f) for f in new]:
        if flav is None or flav not in slots:
            continue
        quarks, antiquarks = slots[flav]
        for k in quarks:
            anchor = (0 if kind == CLASS_A else 1) if kind != CLASS_N else -1
            pointers.append((k, 1 + 2 * kind, anchor))
        for j, k in enumerate(antiquarks):
            if kind == CLASS_N:
                # the antiquark of a new flavour pairs with its j-th quark
                anchor = incoming_count + quarks[j] if j < len(quarks) else -1
            else:
                anchor = 0 if kind == CLASS_A else 1
            pointers.append((k, 2 + 2 * kind, anchor))
    return (a, b), lines, token, pointers


def flavor_sequence_steps(flavors, incoming_count, leg_count, pdg_color_types, ring):
    """The step paths of the flavours (resolved order) for
    ms.DiscreteFlavorSequence, as its constructor keyword arguments."""
    if incoming_count != 2:
        raise UnsupportedFlavorSequence("the flavour sequence needs two incoming legs")
    initials, tokens, initial_types = {}, {}, []
    paths, keys = [], []
    for flavor in flavors:
        pair, lines, token, pointers = flavor_path(
            flavor, incoming_count, pdg_color_types)
        if pair not in initials:
            initials[pair] = len(initials)
            roles = leg_roles(flavor["options"][0], incoming_count, pdg_color_types)
            initial_types.append([role_type(roles[0]), role_type(roles[1])])
        token_id = tokens.setdefault(token, len(tokens))
        steps = [(STEP_I, initials[pair], 0, -1), (STEP_L, lines, 0, -1),
                 (STEP_C, token_id, 0, -1)]
        steps += [(STEP_P, slot, code, anchor) for slot, code, anchor in pointers]
        paths.append(steps)
        keys.append(tuple(step[1] for step in steps))
    # entries that share a path: rank R by option rows and colour index
    members = collections.defaultdict(list)
    for index, key in enumerate(keys):
        members[key].append(index)
    for key, group in members.items():
        if len(group) == 1:
            continue
        group.sort(key=lambda i: (sorted(map(tuple, flavors[i]["options"])),
                                  flavors[i].get("color_index", 0), i))
        for rank, index in enumerate(group):
            paths[index].append((STEP_R, rank, 0, -1))
    depth = max(len(path) for path in paths)
    for path in paths:
        path += [(STEP_PAD, 0, 0, -1)] * (depth - len(path))
    labels = [tuple(step[1] for step in path) for path in paths]
    if len(set(labels)) != len(labels):
        raise RuntimeError("flavour sequence: two flavours share a step path")
    check_prefix_consistency(paths)
    return dict(
        flavor_steps=[[step[1] for step in path] for path in paths],
        step_kinds=[[step[0] for step in path] for path in paths],
        step_types=[[step[2] for step in path] for path in paths],
        step_anchors=[[step[3] for step in path] for path in paths],
        flavor_weights=[flavor_weight(flavor) for flavor in flavors],
        initial_types=initial_types,
        token_count=len(tokens),
        ring_order=list(ring),
        incoming_count=incoming_count,
        leg_count=leg_count,
    )


def check_prefix_consistency(paths):
    """Flavours with the same prefix take the same kind of next step, with
    the same type and anchor: the sampler stores these per prefix."""
    seen = {}
    for path in paths:
        for depth, step in enumerate(path):
            prefix = tuple(s[1] for s in path[:depth])
            meta = (step[0], step[2], step[3])
            if seen.setdefault(prefix, meta) != meta:
                raise RuntimeError(
                    f"flavour sequence: prefix {prefix} has steps {seen[prefix]} "
                    f"and {meta}")


def subprocess_steps(meta, flavors=None):
    """flavor_sequence_steps of a subprocess meta (subprocesses.json entry)."""
    flavors = meta["flavors"] if flavors is None else flavors
    return flavor_sequence_steps(
        flavors, len(meta["incoming"]), len(meta["incoming"]) + len(meta["outgoing"]),
        meta["pdg_color_types"], meta["phasespace_channels"][0]["order"])


# --- checks for tests and diagnostics -------------------------------------

def chains_from_order(order, roles):
    """Colour lines (3 8* -3) read along the cyclic order, 'trace' for gluons
    only, None for an invalid word."""
    coloured = [leg for leg in order if abs(roles[leg]) != 1]
    if all(roles[leg] == 8 for leg in coloured):
        return "trace"
    start = next(k for k, leg in enumerate(coloured) if roles[leg] == 3)
    blocks, current = [], None
    for leg in coloured[start:] + coloured[:start]:
        role = roles[leg]
        if role == 3:
            if current is not None:
                return None
            current = [leg]
        elif current is None:
            return None
        else:
            current.append(leg)
            if role == -3:
                blocks.append(tuple(current))
                current = None
    return None if current is not None else blocks


def chains_from_tags(flow, roles, incoming_count):
    """Colour lines of LHE-style colour tags, read all-outgoing."""
    tags = [tuple(reversed(t)) if i < incoming_count else tuple(t)
            for i, t in enumerate(flow)]
    by_anti = {anti: i for i, (_, anti) in enumerate(tags) if anti}
    chains = []
    for i, role in enumerate(roles):
        if role == 3:
            chain, current = [i], i
            while roles[current] != -3:
                current = by_anti[tags[current][0]]
                chain.append(current)
            chains.append(tuple(chain))
    return chains


def color_flow_matches(flavor, meta):
    """Whether the colour lines of the slots along the channel order are those
    of the entry's colour tags (always for an [amplicol] entry with quarks)."""
    row = flavor["options"][0]
    ninc = len(meta["incoming"])
    roles = leg_roles(row, ninc, meta["pdg_color_types"])
    blocks = chains_from_order(meta["phasespace_channels"][0]["order"], roles)
    if blocks == "trace":
        return True
    if blocks is None:
        return False
    tags = chains_from_tags(meta["color_flows"][flavor["color_index"]], roles, ninc)
    return set(blocks) == set(tags)


def merged_classes(steps):
    """Flavour indices per path without its R and PAD steps."""
    classes = collections.defaultdict(list)
    for f, (labels, kinds) in enumerate(zip(steps["flavor_steps"], steps["step_kinds"])):
        key = tuple(l for l, k in zip(labels, kinds) if k not in (STEP_R, STEP_PAD))
        classes[key].append(f)
    return classes


def trie_node_count(steps, with_r=True):
    """Prefix-tree nodes of the paths (I..P, plus R), without the root."""
    nodes = set()
    for labels, kinds in zip(steps["flavor_steps"], steps["step_kinds"]):
        path = [l for l, k in zip(labels, kinds)
                if k != STEP_PAD and (with_r or k != STEP_R)]
        for depth in range(1, len(path) + 1):
            nodes.add(tuple(path[:depth]))
    return len(nodes)


def class_weight_closed_form(flavor, spare_count, partner_share=True):
    """Total weight of the merged class of an entry of a massless QCD
    subprocess: perm(spare, new) prod n_s! 2^[a != b] sigma_share."""
    row = flavor["options"][0]
    a, b = row[0], row[1]
    flav_a = abs(a) if a != 21 else None
    flav_b = abs(b) if b != 21 and abs(b) != flav_a else None
    new = {abs(p) for p in row[2:] if p != 21 and abs(p) not in (flav_a, flav_b)}
    weight = math.perm(spare_count, len(new))
    for count in collections.Counter(row[2:]).values():
        weight *= math.factorial(count)
    weight *= 2 if a != b else 1
    if partner_share:
        weight /= len(flavor["channels"])
    return weight
