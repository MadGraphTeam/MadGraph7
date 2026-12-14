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
"""The step sequences of [amplicol] flavours for ms.DiscreteFlavorSequence
(madgraph.mg7.flavor_sequence), on two pp > 3j subprocesses. With
FSAMP_OUTPUTS=<output dir>[:<output dir>...] the checks also run on every
subprocess of those [amplicol] outputs."""

import collections
import json
import os
import unittest

import madgraph.mg7.flavor_sequence as fs
from madgraph.iolibs.export_amplicol import resolve_color_flows

FIXTURE = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "input_files",
    "amplicol_3j_flavors.json")


def subprocess_metas():
    metas = json.load(open(FIXTURE))
    for path in filter(None, os.environ.get("FSAMP_OUTPUTS", "").split(":")):
        # each colour table is written once, see share_color_flows
        metas += resolve_color_flows(
            json.load(open(os.path.join(path, "SubProcesses", "subprocesses.json"))))
    return metas


def prior_factors(meta):
    return [dict(f, prior_factor=f["factor"] / len(f["channels"])) for f in meta["flavors"]]


class TestFlavorSequence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.metas = subprocess_metas()
        cls.steps = [fs.subprocess_steps(meta, prior_factors(meta)) for meta in cls.metas]

    def test_paths_are_unique_and_padded(self):
        for steps in self.steps:
            paths = [tuple(path) for path in steps["flavor_steps"]]
            self.assertEqual(len(set(paths)), len(paths))
            self.assertEqual(len({len(path) for path in paths}), 1)
            for kinds in steps["step_kinds"]:
                self.assertEqual(kinds[:3], [fs.STEP_I, fs.STEP_L, fs.STEP_C])
                tail = kinds[3:]
                # P steps, at most one R, then padding
                n_p = sum(1 for k in tail if k == fs.STEP_P)
                self.assertTrue(all(k == fs.STEP_P for k in tail[:n_p]))
                rest = tail[n_p:]
                self.assertTrue(all(k == fs.STEP_PAD for k in rest[rest[:1] == [fs.STEP_R]:]))

    def test_fixture_counts(self):
        # entries and merged classes of the two pp > 3j subprocesses
        self.assertEqual([len(s["flavor_steps"]) for s in self.steps[:2]], [63, 74])
        self.assertEqual([len(fs.merged_classes(s)) for s in self.steps[:2]], [63, 74])
        self.assertEqual([fs.trie_node_count(s) for s in self.steps[:2]], [213, 303])

    def test_class_weights_have_the_closed_form(self):
        for meta, steps in zip(self.metas, self.steps):
            flavors = meta["flavors"]
            initial = {abs(p) for f in flavors for p in f["options"][0] if p != 21}
            for members in fs.merged_classes(steps).values():
                total = sum(steps["flavor_weights"][f] for f in members)
                first = flavors[members[0]]
                row = first["options"][0]
                beams = {abs(p) for p in row[:2] if p != 21}
                spare = len(initial) - len(beams)
                self.assertAlmostEqual(total, fs.class_weight_closed_form(first, spare))

    def test_next_step_is_a_function_of_the_prefix(self):
        for steps in self.steps:
            seen = {}
            for labels, kinds, types, anchors in zip(
                    steps["flavor_steps"], steps["step_kinds"], steps["step_types"],
                    steps["step_anchors"]):
                for depth in range(len(labels)):
                    meta = (kinds[depth], types[depth], anchors[depth])
                    self.assertEqual(seen.setdefault(tuple(labels[:depth]), meta), meta)

    def test_slots_and_channel_order_give_the_colour_flow(self):
        for meta in self.metas:
            for flavor in meta["flavors"]:
                self.assertTrue(fs.color_flow_matches(flavor, meta))

    def test_initial_pairs_and_mirror(self):
        for meta, steps in zip(self.metas, self.steps):
            pairs = {}
            for flavor, labels in zip(meta["flavors"], steps["flavor_steps"]):
                a, b = flavor["options"][0][:2]
                self.assertEqual(pairs.setdefault((a, b), labels[0]), labels[0])
                self.assertEqual(flavor["mirror"], a != b)
            for a, b in pairs:
                self.assertTrue(a == b or (b, a) not in pairs)
            self.assertEqual(len(steps["initial_types"]), len(pairs))

    def test_weights_are_those_of_flavor_levels(self):
        meta = self.metas[0]
        flavors = prior_factors(meta)
        expected = [f["prior_factor"] * (2.0 if f["mirror"] else 1.0) for f in flavors]
        self.assertEqual(self.steps[0]["flavor_weights"], expected)

    def test_at_most_two_lines(self):
        meta = self.metas[0]
        kept = [f for f in meta["flavors"]
                if sum(1 for p in f["options"][0] if p != 21) // 2 <= 2]
        steps = fs.subprocess_steps(meta, kept)
        self.assertEqual(len(steps["flavor_steps"]), len(kept))
        self.assertLessEqual(max(path[1] for path in steps["flavor_steps"]), 2)

    def test_colour_neutral_legs_and_duplicates(self):
        # u u~ > e+ e- g and u u~ > mu+ mu- g share all coloured steps: R
        types = {"2": 3, "-2": -3, "21": 8, "11": 1, "-11": 1, "13": 1, "-13": 1}
        flavors = [
            dict(options=[[2, -2, -11, 11, 21]], factor=1.0, mirror=True, color_index=0),
            dict(options=[[2, -2, -13, 13, 21]], factor=1.0, mirror=True, color_index=0),
            dict(options=[[21, 2, -11, 11, 2]], factor=1.0, mirror=True, color_index=0),
        ]
        steps = fs.flavor_sequence_steps(flavors, 2, 5, types, [0, 4, 1, 2, 3])
        kinds = steps["step_kinds"]
        self.assertEqual(kinds[0][-1], fs.STEP_R)
        self.assertEqual(kinds[1][-1], fs.STEP_R)
        # ranked by option rows: -13 sorts before -11
        self.assertEqual([steps["flavor_steps"][f][-1] for f in (0, 1)], [1, 0])
        # the neutral legs are never pointed at
        for labels, k in zip(steps["flavor_steps"], kinds):
            for label, kind in zip(labels, k):
                if kind == fs.STEP_P:
                    self.assertNotIn(label, (0, 1))
        self.assertEqual(steps["flavor_steps"][2][1], 1)
        self.assertEqual(steps["initial_types"],
                         [[fs.TYPE_SINK, fs.TYPE_SOURCE], [fs.TYPE_OCTET, fs.TYPE_SINK]])

    def test_unsupported_legs(self):
        types = {"2": 3, "-2": -3, "21": 8, "9000006": 6}
        flavors = [dict(options=[[2, -2, 9000006, 21]], factor=1.0, mirror=True)]
        with self.assertRaises(fs.UnsupportedFlavorSequence):
            fs.flavor_sequence_steps(flavors, 2, 4, types, [0, 1, 2, 3])
        with self.assertRaises(fs.UnsupportedFlavorSequence):
            fs.flavor_sequence_steps(flavors, 1, 4, types, [0, 1, 2, 3])

    def test_identical_quarks_take_increasing_slots(self):
        for steps in self.steps:
            for labels, kinds, types in zip(
                    steps["flavor_steps"], steps["step_kinds"], steps["step_types"]):
                placed = collections.defaultdict(list)
                for label, kind, code in zip(labels, kinds, types):
                    if kind == fs.STEP_P:
                        placed[code].append(label)
                for code, slots in placed.items():
                    if code <= 4:
                        self.assertEqual(slots, sorted(slots))


class TestFlavorSamplerRunCard(unittest.TestCase):

    def test_default_keeps_the_levels_sampler(self):
        from madgraph.various.banner import RunCardMG7
        madnis = RunCardMG7()["madnis"]
        self.assertEqual(madnis["flavor_sampler"], "levels")
        self.assertTrue(madnis["flavor_levels"])
        self.assertEqual(madnis["flavor_seq_floor_prior"], 0.03)
        self.assertEqual(madnis["flavor_seq_features"], "momenta")

    def test_round_trip_and_validation(self):
        import io
        from madgraph.various.banner import RunCardMG7
        card = RunCardMG7()
        card.set("madnis.flavor_sampler", "sequence", user=True)
        card.set("madnis.flavor_seq_train_temper", 0.1, user=True)
        out = io.StringIO()
        card.write(out)
        self.assertIn('flavor_sampler = "sequence"', out.getvalue())
        back = RunCardMG7(out.getvalue())
        self.assertEqual(back["madnis"]["flavor_sampler"], "sequence")
        self.assertEqual(back["madnis"]["flavor_seq_train_temper"], 0.1)
        with self.assertRaises(Exception):
            card.set("madnis.flavor_sampler", "flow", user=True, raiseerror=True)


if __name__ == "__main__":
    unittest.main()
