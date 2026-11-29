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
        quark_scale = run(clustering, momenta)[3][:, 2]
        union_scale = run(union, momenta[:1])[3][0, 2]
        assert union_scale < CM_ENERGY
        unmatched = quark_scale == CM_ENERGY
        np.testing.assert_allclose(quark_scale[~unmatched], union_scale)
        expected = s_channel_share(event)
        error = np.sqrt(expected * (1 - expected) / EVENTS)
        assert abs(np.mean(unmatched) - expected) < 5 * error + 1e-3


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


def test_the_topology_constructor_draws_alike(process):
    """The propagator draw of a clustering built from topologies runs from the
    same table as one built from classes of the same diagrams."""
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
        assert list(topologies.propagator_masses) == list(classes.propagator_masses)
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
    machine = list(clustering.cluster_state_machine)
    (table,) = clustering.pick_tables
    assert machine[table] == 0
    count = machine[table + 1]
    line_count = machine[table + 3]
    lines = machine[table + 4 : table + 4 + 2 * line_count]
    pairs = list(zip(lines[::2], lines[1::2]))
    assert len(set(pairs)) == line_count
    roots = set()
    used = set()
    entry = table + 4 + 2 * line_count
    for _ in range(count):
        roots.add(machine[entry])
        positions = machine[entry + 2 : entry + 2 + machine[entry + 1]]
        # n - 3 propagators, none twice
        assert len(positions) == len(pdg_ids) - 3
        assert len({pairs[p][0] & 0xFFF for p in positions}) == len(positions)
        used.update(positions)
        entry += 2 + machine[entry + 1]
    assert entry == len(machine)
    assert used == set(range(line_count))
    starts = {s for s in clustering.diagram_start_states if s}
    assert roots == starts


def test_shared_lines_are_listed_once():
    """The s- and t-channel diagrams of u g > W+ d share the W line: the table
    lists three distinct propagators, the t-channel quark by its beam 2 side."""
    clustering = ug_clustering("diagram")
    machine = list(clustering.cluster_state_machine)
    (table,) = clustering.pick_tables
    assert machine[table + 1] == 2
    assert machine[table + 3] == 3
    masks = [machine[table + 4 + 2 * i] & 0xFFF for i in range(3)]
    entry = table + 4 + 2 * 3
    drawn = []
    for _ in range(2):
        positions = machine[entry + 2 : entry + 2 + machine[entry + 1]]
        drawn.append([masks[p] for p in positions])
        entry += 2 + machine[entry + 1]
    assert drawn == [[0b01100, 0b11100], [0b01100, 0b10010]]
