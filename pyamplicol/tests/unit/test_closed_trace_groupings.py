# SPDX-License-Identifier: 0BSD
"""The groupings of external gluons into closed traces.

A request whose trees exchange a colour singlet between gluon groups gets
every set of pairwise disjoint candidate groups (``disjoint_groupings``) or,
without quark lines, every set partition of its gluons into two or more
groups of two or more (``_set_partitions``). Both are enumerated from the
valid outputs only: a grouping is extended by a later disjoint group, a
partition by a group of the smallest remaining label. The order is that of
the exhaustive enumeration they replace (the on-the-fly colour-flow order
depends on it), and ``g g > t t~ g g g g``, whose 57 candidate groups have
2^57 - 1 subsets, gives its 202 groupings at once.
"""

from __future__ import annotations

import itertools
import random
import time

from pyamplicol.generation.singlet_exchange import _set_partitions, disjoint_groupings


def _exhaustive_groupings(groups):
    groups = sorted(groups)
    found = []
    for size in range(1, len(groups) + 1):
        for chosen in itertools.combinations(groups, size):
            labels = [label for group in chosen for label in group]
            if len(labels) == len(set(labels)):
                found.append(tuple(chosen))
    return tuple(found)


def _exhaustive_partitions(labels):
    if not labels:
        return [()]
    first, rest = labels[0], labels[1:]
    result = []
    for partition in _exhaustive_partitions(rest):
        result.append(((first,), *partition))
        for index, group in enumerate(partition):
            result.append(
                (*partition[:index], (first, *group), *partition[index + 1 :])
            )
    return sorted(tuple(sorted(tuple(sorted(g)) for g in p)) for p in result)


def test_the_groupings_and_their_order_equal_the_exhaustive_enumeration() -> None:
    rng = random.Random(7)
    for _ in range(300):
        labels = list(range(1, rng.randint(2, 8) + 1))
        groups = {
            tuple(sorted(rng.sample(labels, rng.randint(1, min(4, len(labels))))))
            for _ in range(rng.randint(1, 12))
        }
        assert disjoint_groupings(groups) == _exhaustive_groupings(groups), groups
    for count in range(9):
        labels = tuple(range(1, count + 1))
        partitions = _exhaustive_partitions(labels)
        assert _set_partitions(labels) == partitions
        assert _set_partitions(labels, minimum_group=2) == [
            partition
            for partition in partitions
            if all(len(group) >= 2 for group in partition)
        ]


def test_counts_at_eight_and_ten_gluon_labels() -> None:
    # Disjoint sets of gluon pairs: sum over k of C(n, 2k) (2k - 1)!!.
    # Partitions into two or more groups of two or more: the associated Bell
    # numbers (OEIS A000296) less the one-group partition.
    for count, pairings, partitions in ((8, 763, 714), (10, 9495, 17721)):
        labels = tuple(range(1, count + 1))
        assert len(disjoint_groupings(itertools.combinations(labels, 2))) == pairings
        assert (
            len(
                [
                    partition
                    for partition in _set_partitions(labels, minimum_group=2)
                    if len(partition) >= 2
                ]
            )
            == partitions
        )


def test_six_gluons_beside_a_quark_line_give_202_groupings_at_once() -> None:
    """``g g > t t~ g g g g`` at QCD 6, QED 1, HIG 1: every set of two or
    more of its six gluons is a candidate group (57 of them)."""

    gluons = (1, 2, 5, 6, 7, 8)
    groups = [
        group
        for size in range(2, len(gluons) + 1)
        for group in itertools.combinations(gluons, size)
    ]
    assert len(groups) == 57
    started = time.perf_counter()
    groupings = disjoint_groupings(groups)
    assert time.perf_counter() - started < 1.0
    assert len(groupings) == 202
    assert groupings[:2] == (((1, 2),), ((1, 2, 5),))
    assert all(len(grouping) <= 3 for grouping in groupings)
