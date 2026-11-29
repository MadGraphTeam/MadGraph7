"""The diagram of a per-diagram MLM history drawn from its propagators
(ClusteringDiagramWeight.propagator, kernels/mlm.hpp draw_diagram): the draw
[amplicol] subprocesses use, and madmatrix ones with
clustering_diagram_weight = "propagator", instead of the matrix element's
single-diagram weights |A_i|^2."""

import numpy as np
import pytest

import madspace as ms
from test_mlm import (  # noqa: F401 (process is a fixture)
    CM_ENERGY,
    fixture_class,
    fixture_masses,
    make_clustering,
    process,
    run,
    sample_momenta,
)

pytestmark = pytest.mark.cpu_only

M_W, W_W = 80.419, 2.0476
EVENTS = 20000

# u g > e+ ve d: legs u(0) g(1) e+(2) ve(3) d(4)
UG_PDGS = [2, 21, -11, 12, 1]
FULL = (1 << 5) - 1
W_LINE = ms.ClusteringLine(0b01100, 24, M_W, W_W)
# u g > u* > W+ d: the s-channel quark joins e+ ve d
S_CHANNEL = [W_LINE, ms.ClusteringLine(0b11100, 2, 0.0, 0.0)]
# u > W+ d*, d* g > d: the t-channel quark between (g, d) and (u, W), from
# both beams
T_CHANNEL = [
    W_LINE,
    ms.ClusteringLine(0b10010, 1, 0.0, 0.0),
    ms.ClusteringLine(FULL ^ 0b10010, 1, 0.0, 0.0),
]


def boost_z(p, rapidity):
    ch, sh = np.cosh(rapidity), np.sinh(rapidity)
    return np.array([ch * p[0] + sh * p[3], p[1], p[2], sh * p[0] + ch * p[3]])


def two_body(mass_sum_frame, m1, m2, cos_theta, phi):
    """Momenta of a 1 > 2 decay at rest: (p1, p2), masses m1 and m2."""
    m = mass_sum_frame
    e1 = (m * m + m1 * m1 - m2 * m2) / (2 * m)
    k = np.sqrt(max(e1 * e1 - m1 * m1, 0.0))
    sin_theta = np.sqrt(1 - cos_theta**2)
    n = np.array([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta])
    p1 = np.concatenate([[e1], k * n])
    p2 = np.concatenate([[m - e1], -k * n])
    return p1, p2


def boost(p, by):
    """p boosted by the four-momentum by (to the frame where by moves)."""
    m = np.sqrt(by[0] ** 2 - by[1:] @ by[1:])
    beta = by[1:] / by[0]
    gamma = by[0] / m
    bp = beta @ p[1:]
    b2 = beta @ beta
    gamma2 = (gamma - 1) / b2 if b2 > 0 else 0.0
    return np.concatenate(
        [[gamma * (p[0] + bp)], p[1:] + gamma2 * bp * beta + gamma * beta * p[0]]
    )


def ug_event(sqrt_s, cos_theta, rapidity, cos_lepton=0.3, phi_lepton=1.1):
    """u g > W+ (> e+ ve) d with an on-shell W, legs in UG_PDGS order."""
    half = sqrt_s / 2
    u = np.array([half, 0.0, 0.0, half])
    g = np.array([half, 0.0, 0.0, -half])
    w, d = two_body(sqrt_s, M_W, 0.0, cos_theta, 0.4)
    e, nu = two_body(M_W, 0.0, 0.0, cos_lepton, phi_lepton)
    e, nu = boost(e, w), boost(nu, w)
    return np.array([boost_z(p, rapidity) for p in (u, g, e, nu, d)])


def invariant(p):
    return p[0] ** 2 - p[1:] @ p[1:]


def s_channel_share(event):
    """The probability of the s-channel diagram: the W line is common, and a
    massless quark line weighs |p^2| / p^4 = 1 / |p^2|."""
    s_hat = invariant(event[2] + event[3] + event[4])
    t = invariant(event[4] - event[1])
    return (1 / abs(s_hat)) / (1 / abs(s_hat) + 1 / abs(t))


def ug_clustering(history, **kwargs):
    return ms.MLMClustering(
        [ms.ClusteringClass(UG_PDGS, [S_CHANNEL, T_CHANNEL])],
        [0],
        [0.0] * 5,
        cm_energy=CM_ENERGY,
        clustering_history=getattr(ms.MLMClustering.ClusteringHistory, history),
        **kwargs,
    )


EVENT_POINTS = [(300.0, 0.0, 0.2), (200.0, 0.7, -0.5), (600.0, -0.4, 1.0)]


def test_a_class_draws_by_its_propagators():
    clustering = ug_clustering("diagram")
    assert clustering.picks_diagram
    assert clustering.diagram_weight == ms.MLMClustering.ClusteringDiagramWeight.propagator
    assert len(clustering.pick_tables) == 1
    for point in EVENT_POINTS:
        event = ug_event(*point)
        momenta = np.repeat(event[None], EVENTS, axis=0)
        diagram = run(clustering, momenta)[4]
        assert set(np.unique(diagram)) <= {0, 1}
        expected = s_channel_share(event)
        error = np.sqrt(expected * (1 - expected) / EVENTS)
        assert abs(np.mean(diagram == 0) - expected) < 5 * error + 1e-3


def test_madevent_history_falls_back_to_the_drawn_diagram():
    """Over every diagram the madevent measure clusters the quark into the
    gluon beam (a jet); along the s-channel diagram it clusters with the W, no
    jet. madevent's rule keeps the first unless the drawn diagram is the
    s-channel one, whose quark is then left unmatched at sqrt(s)."""
    clustering = ug_clustering(
        "madevent",
        clustering_measure=ms.MLMClustering.ClusteringMeasure.madevent,
        scale_scheme=ms.MLMClustering.ScaleScheme.madevent,
    )
    union = ug_clustering(
        "all_diagrams",
        clustering_measure=ms.MLMClustering.ClusteringMeasure.madevent,
        scale_scheme=ms.MLMClustering.ScaleScheme.madevent,
    )
    for point in EVENT_POINTS:
        event = ug_event(*point)
        momenta = np.repeat(event[None], EVENTS, axis=0)
        outputs = run(clustering, momenta)
        quark_scale = outputs[3][:, 2]
        union_scale = run(union, momenta[:1])[3][0, 2]
        assert union_scale < CM_ENERGY
        unmatched = quark_scale == CM_ENERGY
        np.testing.assert_allclose(quark_scale[~unmatched], union_scale)
        expected = s_channel_share(event)
        error = np.sqrt(expected * (1 - expected) / EVENTS)
        assert abs(np.mean(unmatched) - expected) < 5 * error + 1e-3
        # the diagram output is the drawn one, also where the history over
        # every diagram was kept
        np.testing.assert_array_equal(outputs[4] == 0, unmatched)


def test_a_line_between_two_flavours_rules_its_diagram_out():
    """u u~ > u u~ through an s- and a t-channel gluon: for the flavours of
    u u~ > c c~ the t-channel gluon would join u and c, so only the s-channel
    diagram is drawn."""
    pdgs = [2, -2, 2, -2]
    full = (1 << 4) - 1
    s_gluon = [ms.ClusteringLine(0b1100, 21, 0.0, 0.0)]
    t_gluon = [
        ms.ClusteringLine(0b1010, 21, 0.0, 0.0),
        ms.ClusteringLine(full ^ 0b1010, 21, 0.0, 0.0),
    ]
    clustering = ms.MLMClustering(
        [ms.ClusteringClass(pdgs, [s_gluon, t_gluon])],
        [0, 0],
        [0.0] * 4,
        cm_energy=CM_ENERGY,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
    )
    half = 250.0
    p3, p4 = two_body(2 * half, 0.0, 0.0, 0.5, 0.3)
    event = np.array(
        [[half, 0, 0, half], [half, 0, 0, -half], p3, p4], dtype=float
    )
    momenta = np.repeat(event[None], 4000, axis=0)
    leg_flavors = [2, 2, 2, 2, 2, 2, 4, 4]
    draw = ms.MLMClusteringWithFlavors(clustering, leg_flavors)
    same = np.asarray(draw(momenta, np.zeros(4000, dtype=np.int32))[4])
    other = np.asarray(draw(momenta, np.ones(4000, dtype=np.int32))[4])
    assert set(np.unique(same)) == {0, 1}
    assert set(np.unique(other)) == {0}
    assert clustering.has_flavor_dependent_clusterings
    # with no diagram left the history is the union's and no diagram is drawn
    t_only = ms.MLMClustering(
        [ms.ClusteringClass(pdgs, [t_gluon])],
        [0, 0],
        [0.0] * 4,
        cm_energy=CM_ENERGY,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
    )
    draw = ms.MLMClusteringWithFlavors(t_only, leg_flavors)
    none_left = np.asarray(draw(momenta[:10], np.ones(10, dtype=np.int32))[4])
    assert set(np.unique(none_left)) == {-1}


def decode_table(clustering, table):
    """A diagram-draw table of the clustering's state machine, as draw_diagram
    in kernels/mlm.hpp lays it out: its union root, its distinct lines as
    (mask, mass, width, same-flavour word), its flavour masks as sets of
    flavour indices, whether its diagrams differ in their QCD vertices, and
    per diagram its root, index, flavour mask position, QCD vertex count less
    the largest and line positions."""
    machine = list(clustering.cluster_state_machine)
    masses = list(clustering.propagator_masses)
    widths = list(clustering.propagator_widths)
    union_root, count, _, line_count, words, mask_count, couplings = machine[
        table : table + 7
    ]
    at = table + 7
    lines = []
    for _ in range(line_count):
        word, legs = machine[at : at + 2]
        index = word >> 12
        mass, width = (masses[index - 1], widths[index - 1]) if index else (0.0, 0.0)
        lines.append((word & 0xFFF, mass, width, legs))
        at += 2
    flavor_masks = []
    for _ in range(mask_count):
        bits = machine[at : at + words]
        flavor_masks.append(
            {31 * w + b for w, word in enumerate(bits) for b in range(31) if word >> b & 1}
        )
        at += words
    diagrams = []
    for _ in range(count):
        root, index, flavors, coupling, length = machine[at : at + 5]
        diagrams.append(
            {
                "root": root,
                "index": index,
                "flavors": flavors,
                "coupling": coupling,
                "lines": machine[at + 5 : at + 5 + length],
            }
        )
        at += 5 + length
    assert couplings == any(d["coupling"] for d in diagrams)
    return {
        "union_root": union_root,
        "lines": lines,
        "flavor_masks": flavor_masks,
        "diagrams": diagrams,
        "end": at,
    }


def drawn_lines(table):
    """Per diagram index, its lines as a set and its coupling and flavour mask."""
    return {
        diagram["index"]: (
            frozenset(table["lines"][p] for p in diagram["lines"]),
            diagram["coupling"],
            diagram["flavors"],
        )
        for diagram in table["diagrams"]
    }


def test_the_topology_constructor_draws_alike(process):
    """The propagator draw of a clustering built from topologies runs from the
    same table as one built from classes of the same diagrams: each diagram,
    numbered alike by both, with the same propagators, couplings and flavours."""
    name, diagrams, pdg_ids = process
    for history in ("diagram", "madevent"):
        topologies = make_clustering(
            diagrams,
            external_pdg_ids=pdg_ids,
            clustering_history=getattr(ms.MLMClustering.ClusteringHistory, history),
            diagram_weight=ms.MLMClustering.ClusteringDiagramWeight.propagator,
        )
        classes = ms.MLMClustering(
            [fixture_class(diagrams, pdg_ids)],
            [0],
            fixture_masses(diagrams),
            cm_energy=CM_ENERGY,
            clustering_history=getattr(ms.MLMClustering.ClusteringHistory, history),
        )
        assert topologies.picks_diagram and classes.picks_diagram
        (topology_table,) = topologies.pick_tables
        (class_table,) = classes.pick_tables
        from_topologies = drawn_lines(decode_table(topologies, topology_table))
        from_classes = drawn_lines(decode_table(classes, class_table))
        assert from_topologies == from_classes
        momenta = sample_momenta(diagrams, batch_size=50)
        for out in run(topologies, momenta)[:4] + run(classes, momenta)[:4]:
            assert np.all(np.isfinite(out)) and np.all(out > 0)


def test_the_amplitude_draw_is_left_to_the_matrix_element(process):
    """With the default diagram weight a per-diagram history is still drawn
    from the matrix element (build_from_start_state), not by the clustering."""
    name, diagrams, pdg_ids = process
    clustering = make_clustering(
        diagrams,
        external_pdg_ids=pdg_ids,
        clustering_history=ms.MLMClustering.ClusteringHistory.madevent,
    )
    assert not clustering.picks_diagram
    assert list(clustering.pick_tables) == []
    assert len(clustering.diagram_start_states) > 0


def test_every_diagram_of_the_table_has_its_history(process):
    name, diagrams, pdg_ids = process
    clustering = make_clustering(
        diagrams,
        external_pdg_ids=pdg_ids,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
        diagram_weight=ms.MLMClustering.ClusteringDiagramWeight.propagator,
    )
    (offset,) = clustering.pick_tables
    table = decode_table(clustering, offset)
    assert table["union_root"] == 0
    assert len(set(table["lines"])) == len(table["lines"])
    assert table["flavor_masks"] == []
    used = set()
    starts = list(clustering.diagram_start_states)
    for diagram in table["diagrams"]:
        # n - 3 propagators, none twice, and the diagram's own history
        assert len(diagram["lines"]) == len(pdg_ids) - 3
        assert len({table["lines"][p][0] for p in diagram["lines"]}) == len(
            diagram["lines"]
        )
        assert starts[diagram["index"]] == diagram["root"]
        # every vertex of g g > t t~ g g is a QCD one, and every flavour has it
        assert diagram["coupling"] == 0 and diagram["flavors"] == -1
        used.update(diagram["lines"])
    assert table["end"] == len(clustering.cluster_state_machine)
    assert used == set(range(len(table["lines"])))
    assert {d["root"] for d in table["diagrams"]} == {s for s in starts if s}


def test_shared_lines_are_listed_once():
    """The s- and t-channel diagrams of u g > W+ d share the W line: the table
    lists three distinct propagators, the t-channel quark by its beam 2 side."""
    clustering = ug_clustering("diagram")
    (offset,) = clustering.pick_tables
    table = decode_table(clustering, offset)
    assert len(table["diagrams"]) == 2 and len(table["lines"]) == 3
    drawn = [[table["lines"][p][0] for p in d["lines"]] for d in table["diagrams"]]
    assert drawn == [[0b01100, 0b11100], [0b01100, 0b10010]]
    assert [d["index"] for d in table["diagrams"]] == [0, 1]
    assert [d["coupling"] for d in table["diagrams"]] == [0, 0]


def test_a_diagram_the_flavour_lacks_is_not_drawn(process):
    """A diagram the matrix element has for some flavours only (its active
    flavours) is drawn for those alone, as |A_i|^2 vanishes for the others:
    here diagram 0 exists for flavour 0 only, every other one for flavour 1."""
    name, diagrams, pdg_ids = process
    first = True
    active_flavors = []
    for d in diagrams:
        active_flavors.append([])
        for _ in d["permutations"]:
            active_flavors[-1].append([0] if first else [1])
            first = False
    clustering = make_clustering(
        diagrams,
        external_pdg_ids=pdg_ids,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
        diagram_weight=ms.MLMClustering.ClusteringDiagramWeight.propagator,
        active_flavors=active_flavors,
    )
    assert clustering.has_flavor_dependent_clusterings
    (offset,) = clustering.pick_tables
    table = decode_table(clustering, offset)
    assert sorted(map(sorted, table["flavor_masks"])) == [[0], [1]]
    momenta = sample_momenta(diagrams, batch_size=200)
    flavors = [abs(pid) for pid in pdg_ids] * 2
    draw = ms.MLMClusteringWithFlavors(clustering, flavors)
    flavor_0 = np.asarray(draw(momenta, np.zeros(200, dtype=np.int32))[4])
    flavor_1 = np.asarray(draw(momenta, np.ones(200, dtype=np.int32))[4])
    assert set(np.unique(flavor_0)) == {0}
    assert 0 not in set(np.unique(flavor_1))
    # before the flavour is known every diagram takes part
    assert len(np.unique(run(clustering, momenta)[4])) > 1


def uu_class(pdgs, bosons):
    """u u~ > u u~ through the s- and t-channel exchange of each boson."""
    full = (1 << 4) - 1
    diagrams = []
    for boson in bosons:
        diagrams.append([ms.ClusteringLine(0b1100, boson, 0.0, 0.0)])
        diagrams.append(
            [
                ms.ClusteringLine(0b1010, boson, 0.0, 0.0),
                ms.ClusteringLine(full ^ 0b1010, boson, 0.0, 0.0),
            ]
        )
    return ms.ClusteringClass(pdgs, diagrams)


def test_a_photon_exchange_weighs_less_than_a_gluon_one():
    """A photon exchanged in place of a gluon trades two QCD vertices for two
    electroweak ones: its diagram is drawn qcd_vertex_weight^2 less often."""
    pdgs = [2, -2, 2, -2]
    half = 250.0
    p3, p4 = two_body(2 * half, 0.0, 0.0, 0.5, 0.3)
    event = np.array([[half, 0, 0, half], [half, 0, 0, -half], p3, p4], dtype=float)
    momenta = np.repeat(event[None], EVENTS, axis=0)
    for weight in (2.0, ms.MLMClustering(
        [uu_class(pdgs, [21])], [0], [0.0] * 4, cm_energy=CM_ENERGY
    ).qcd_vertex_weight):
        clustering = ms.MLMClustering(
            [uu_class(pdgs, [21, 22])],
            [0],
            [0.0] * 4,
            cm_energy=CM_ENERGY,
            clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
            qcd_vertex_weight=weight,
        )
        (offset,) = clustering.pick_tables
        table = decode_table(clustering, offset)
        assert [d["coupling"] for d in table["diagrams"]] == [0, 0, -2, -2]
        diagram = run(clustering, momenta)[4]
        expected = 1 / (1 + weight**2)
        error = np.sqrt(expected * (1 - expected) / EVENTS)
        assert abs(np.mean(diagram >= 2) - expected) < 5 * error + 1e-3
    # one coupling order: the couplings change nothing
    gluons = ms.MLMClustering(
        [uu_class(pdgs, [21])],
        [0],
        [0.0] * 4,
        cm_energy=CM_ENERGY,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
        qcd_vertex_weight=2.0,
    )
    (offset,) = gluons.pick_tables
    assert [d["coupling"] for d in decode_table(gluons, offset)["diagrams"]] == [0, 0]


def test_a_class_has_no_history_along_a_given_diagram():
    """A clustering built from classes draws the diagram of each event itself:
    asking it for the history along a given diagram is an error."""
    clustering = ug_clustering("diagram")
    momenta = np.repeat(ug_event(*EVENT_POINTS[0])[None], 4, axis=0)
    with pytest.raises(RuntimeError, match="picks the diagram"):
        along = ms.MLMClusteringAlongDiagram(clustering)
        along(momenta, np.array([0, 1, 0, 1], dtype=np.int32))


def test_classes_of_one_union_but_two_draws_depend_on_the_flavour():
    """Two classes whose unions agree but whose t-channel diagrams differ (a
    500 GeV boson on the lepton pair in the second) share their history over
    every diagram but not their draw: the clustering needs the flavours."""
    heavy = ms.ClusteringLine(0b01100, 24, 500.0, 10.0)
    t_heavy = [heavy] + T_CHANNEL[1:]
    clustering = ms.MLMClustering(
        [
            ms.ClusteringClass(UG_PDGS, [S_CHANNEL, T_CHANNEL]),
            ms.ClusteringClass(UG_PDGS, [S_CHANNEL, t_heavy]),
        ],
        [0, 1],
        [0.0] * 5,
        cm_energy=CM_ENERGY,
        clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
    )
    starts = list(clustering.class_start_states)
    tables = list(clustering.pick_tables)
    assert starts[0] == starts[1] and tables[0] != tables[1]
    assert clustering.has_flavor_dependent_clusterings
    assert not ug_clustering("diagram").has_flavor_dependent_clusterings


def test_a_t_channel_line_needs_both_beams():
    """A class listing a t-channel line from beam 1 only is refused: the draw
    weighs it by its beam 2 side and the clusterings reach it from either."""
    one_side = [W_LINE, ms.ClusteringLine(FULL ^ 0b10010, 1, 0.0, 0.0)]
    with pytest.raises(ValueError, match="one beam only"):
        ms.MLMClustering(
            [ms.ClusteringClass(UG_PDGS, [S_CHANNEL, one_side])],
            [0],
            [0.0] * 5,
            cm_energy=CM_ENERGY,
            clustering_history=ms.MLMClustering.ClusteringHistory.diagram,
        )
