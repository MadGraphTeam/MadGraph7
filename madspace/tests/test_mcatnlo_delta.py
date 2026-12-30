"""MC@NLO-Delta of madspace (MCatNLODelta and its kernels
mcatnlo_delta_scales and mcatnlo_delta_probability) against compute_delta of
MadFKS in the references of test_data/mcatnlo_delta
(mcatnlo_reference/make_mcatnlo_reference.py with --showers pythia8_delta),
call by call of compute_delta at the points of the grid setup of MC@NLO-Delta
runs:

- the Sudakov tables of read_sudakov from vendor/SudGen/sudakov.f of
  MadGraph, which every aMC@NLO output copies,
- the scales at the real momenta, the Born, the Born flow and the hard scale
  of the S event of the call, small ones to ENERGY_ATOL of the collision
  energy: the live connections of each Born leg with
  their starting and stopping scales, dipole masses and Sudakov types, the
  starting scales of the lines of the H event (of its colors of the side
  that MadFKS drew) and of the S event,
- the probability of each leg and of the Born at the connections and the
  sums of the PDFs of MadFKS, to machine precision,
- with the aMC@NLO outputs of MADSPACE_FKS_OUTPUTS, MCatNLODelta with the
  PDFs of madspace, which interpolate other grids (see
  test_mcatnlo_integrand.py), to DENSITY_MEDIAN and DENSITY_RTOL, without
  PDFs to machine precision,
- and the weight lines of the MC@NLO-Delta integrand of each FKS
  configuration at its event (as test_mcatnlo_integrand.py finds it) with
  the hard scale of the S event that MadFKS drew for the configuration, to
  the precision of the events (LINES_RTOL), with PDFs to LINES_DENSITY_RTOL.
"""

import glob
import json
import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients
from mcatnlo_testing import channel_data, masses

import madspace as ms

HERE = os.path.dirname(os.path.realpath(__file__))
DELTA_FILES = sorted(
    glob.glob(os.path.join(HERE, "test_data", "mcatnlo_delta", "*.json"))
)
SUDAKOV = os.path.join(HERE, "..", "..", "vendor", "SudGen", "sudakov.f")
# the outputs of MADSPACE_FKS_OUTPUTS with the processes of the references
OUTPUTS = {"epem_jj", "epem_jjj", "pp_epem", "pp_ttx"}
RTOL = 1e-12
# the scales of small pT from the cancellations in the momenta, which the
# order of the operations (fused multiply-adds) changes, against the
# collision energy
ENERGY_ATOL = 1e-13
# the probability with the PDFs of madspace against that of MadFKS: the
# median and the largest deviation, relative to the probability or 1e-3,
# from the interpolation of the grids near their lowest scale
DENSITY_MEDIAN = 1e-3
DENSITY_RTOL = 5e-2
# the lines of the integrand against those of MadFKS, relative to the
# largest one of a configuration: the events from the inverse of the mapping
# keep about ten digits, and the probability takes the PDFs of madspace
LINES_RTOL = 1e-8
LINES_DENSITY_RTOL = 5e-3
F = ms.batch_float
I = ms.batch_int
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs"
)


def float_type(*shape):
    return ms.Type(ms.DataType.float64, ms.batch_size, list(shape))


def int_type(*shape):
    return ms.Type(ms.DataType.int32, ms.batch_size, list(shape))


def table(values, dtype):
    """A constant of nested lists, first index fastest as the tables of the
    generators."""
    array = np.asarray(values, dtype=dtype)
    return ms.Value(array.flatten(order="F").tolist(), list(array.shape))


def run(build, in_types, out_types, inputs, context):
    fb = ms.FunctionBuilder(
        ms.NamedTypes([(f"in{i}", t) for i, t in enumerate(in_types)]),
        ms.NamedTypes([(f"out{i}", t) for i, t in enumerate(out_types)]),
    )
    outputs = build(fb, *[fb.input(i) for i in range(len(in_types))])
    for i, value in enumerate(outputs):
        fb.output(i, value)
    runtime = ms.FunctionRuntime(fb.function(), context)
    out = runtime(*inputs)
    if len(out_types) == 1:
        out = [out]
    return [np.asarray(x) for x in out]


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


@pytest.fixture(scope="module")
def sudakov():
    from madspace.nlo.mcatnlo import read_sudakov

    return read_sudakov(SUDAKOV)


def reference(path):
    with open(path) as f:
        return json.load(f)


def process_name(path):
    return os.path.basename(path).split("_pythia8")[0]


def calls(channel):
    """The calls of compute_delta of a channel with what they take: per call
    the record, the index of its FKS configuration, the Born of the point,
    the hard scale of the S event and the colors of the H event of its
    configuration (none where the point has no weight lines of it)."""
    result = []
    for point in channel["points"]:
        events = {(e["nFKS"], e["fold"]): e for e in point.get("events", [])}
        histories = [h for fold in point["folds"] for h in fold["histories"]]
        for delta in point.get("deltas", []):
            nfks = delta["nFKSprocess"]
            event = events.get((nfks, 1))
            history = next(h for h in histories if h["nFKSprocess"] == nfks)
            if event is None or "emsca_S_hard" not in event:
                continue
            result.append(
                dict(
                    delta=delta,
                    index=nfks - 1,
                    born=history["p_born"],
                    probne=history["probne"],
                    scale_hard=event["emsca_S_hard"],
                    colors=event.get("colour_H"),
                    h_scales=event.get("emsca_H"),
                )
            )
    return result


def special_flows(fks, flows):
    """Per configuration and flow whether the flow is special for its mother
    (set_QCD_flows of MadFKS)."""
    result = []
    for config in fks["configurations"]:
        i, j = config["i_fks"] - 1, config["j_fks"] - 1
        mother = j if j < i else j - 1
        row = []
        for flow in flows:
            c1, c2 = flow[mother]
            found = False
            for k, leg in enumerate(flow):
                if k == mother or c1 == 0 or c2 == 0:
                    continue
                across = (k < 2) != (mother < 2)
                found |= (leg[0], leg[1]) == ((c1, c2) if across else (c2, c1))
            row.append(int(found))
        result.append(row)
    return result


def delta_scales(context, data, channel, rows, sides):
    """mcatnlo_delta_scales at the calls rows with the sides of their H
    colors."""
    from madspace.nlo.mcatnlo import mcatnlo_event_colors

    fks = channel_data(channel)
    flows, events = mcatnlo_event_colors(fks)
    run_card, param_card = data["run_card"], data["param_card"]
    n = len(fks["born_pdgs"])
    m = n + 1
    colors = [
        [[[c for leg in side for c in leg] for side in flow] for flow in per_flow]
        for per_flow in events
    ]
    event_colors = [
        [side for flow in per_config for side in flow] for per_config in colors
    ]
    mass = param_card["mass"]
    options = [
        float(mass.get("4", 0.0)),
        float(mass.get("5", 0.0)),
        float(run_card.get("maxjetflavor", 4)),
        float(run_card["shower_scale_factor"]),
        float(run_card["ebeam1"]) + float(run_card["ebeam2"]),
    ]
    configs = fks["configurations"]

    def build(fb, *inputs):
        return fb.mcatnlo_delta_scales(
            *inputs,
            ms.Value([c["i_fks"] - 1 for c in configs]),
            ms.Value([c["j_fks"] - 1 for c in configs]),
            table([c["real_pdgs"] for c in configs], np.int32),
            table(event_colors, np.int32),
            table(flows, np.int32),
            table(special_flows(fks, flows), np.int32),
            ms.Value([float(x) for x in masses(data["param_card"], fks["born_pdgs"])]),
            ms.Value(options),
        )

    count = len(rows)
    return run(
        build,
        [ms.batch_four_vec_array(m), ms.batch_four_vec_array(n), I, I, I, F, F, F, F],
        [
            float_type(n, 2, 4),
            int_type(n),
            float_type(2, 4),
            float_type(m, 2),
            float_type(n, 2),
            I,
        ],
        [
            np.array([row["delta"]["p"] for row in rows]),
            np.array([row["born"] for row in rows]),
            np.array([row["index"] for row in rows], dtype=np.int32),
            np.array([row["delta"]["born_flow"] - 1 for row in rows], dtype=np.int32),
            np.asarray(sides, dtype=np.int32),
            np.ones(count),
            np.ones(count),
            np.array([row["scale_hard"] for row in rows]),
            np.full(count, 100.0),
        ],
        context,
    )


def leg_arrays(delta, n):
    """The connections, their numbers and the sums of the PDFs of the legs of
    a call of compute_delta, as mcatnlo_delta_scales gives them and with the
    sums of MadFKS."""
    connections = np.zeros((n, 2, 4))
    counts = np.zeros(n, dtype=np.int32)
    pdfs = np.ones((2, 4))
    for leg in delta["legs"]:
        a = leg["leg"] - 1
        counts[a] = leg["count"]
        for s in range(leg["count"]):
            connections[a, s] = [
                leg["start"][s],
                leg["stop"][s],
                leg["mass"][s],
                leg["sudakov_types"][s],
            ]
            if a < 2:
                pdfs[a, 2 * s] = leg["pdf_stop"][s]
                pdfs[a, 2 * s + 1] = leg["pdf_start"][s]
    return connections, counts, pdfs


def side_of(row, fks):
    """The side of the colors of the H event of a call, 0 where the point has
    no H event of its configuration."""
    from madspace.nlo.mcatnlo import mcatnlo_event_colors

    if row["colors"] is None:
        return 0
    _, events = mcatnlo_event_colors(fks)
    table_sides = events[row["index"]][row["delta"]["born_flow"] - 1]
    sides = [side for side in (0, 1) if table_sides[side] == row["colors"]]
    assert sides, row["colors"]
    return sides[0]


def test_read_sudakov(sudakov):
    """The tables of every type and flavor on the same knots, the knots of
    the grid of SudGen from 1 to 7000 GeV."""
    assert len(sudakov.scales) == 100 and len(sudakov.masses) == 50
    assert sudakov.scales[0] == 1.0 and sudakov.scales[-1] == 7000.0
    assert sudakov.masses[0] == 1.0 and sudakov.masses[-1] == 7000.0
    assert len(sudakov.values) == 4 * 7 * 100 * 50
    values = np.asarray(sudakov.values)
    assert np.all((values >= -1e-12) & (values <= 1 + 1e-12))


@pytest.mark.parametrize(
    "path", DELTA_FILES, ids=lambda path: os.path.basename(path)[:-5]
)
def test_scales_against_madfks(path, context):
    """The connections of the Born legs and the starting scales of the
    lines of the H and S events of every call of compute_delta."""
    data = reference(path)
    run_card = data["run_card"]
    atol = ENERGY_ATOL * (float(run_card["ebeam1"]) + float(run_card["ebeam2"]))
    checked = 0
    for channel in data["channels"]:
        rows = calls(channel)
        if not rows:
            continue
        fks = channel_data(channel)
        n = len(fks["born_pdgs"])
        sides = [side_of(row, fks) for row in rows]
        connections, counts, pdf_scales, h_lines, s_lines, status = delta_scales(
            context, data, channel, rows, sides
        )
        np.testing.assert_array_equal(status, 0)
        for k, row in enumerate(rows):
            delta = row["delta"]
            expected, expected_counts, _ = leg_arrays(delta, n)
            np.testing.assert_array_equal(counts[k], expected_counts)
            np.testing.assert_allclose(connections[k], expected, rtol=RTOL, atol=atol)
            for a in range(2):
                for s in range(expected_counts[a]):
                    np.testing.assert_array_equal(
                        pdf_scales[k, a, 2 * s : 2 * s + 2],
                        connections[k, a, s, 1::-1],
                    )
            # each line of a particle of the H event with the scale of its pair
            for a, (color, anticolor) in enumerate(row["colors"] or []):
                for s, tag in enumerate((color, anticolor)):
                    if tag == 0:
                        assert h_lines[k, a, s] == 0
                        continue
                    b = next(
                        b
                        for b, pair in enumerate(row["colors"])
                        if b != a and tag in (pair[0], pair[1])
                    )
                    np.testing.assert_allclose(
                        h_lines[k, a, s], delta["h_scales"][a][b], rtol=RTOL, atol=atol
                    )
                    np.testing.assert_allclose(
                        h_lines[k, a, s], row["h_scales"][a][b], rtol=RTOL, atol=atol
                    )
            flow = sorted(channel["born_flows"], key=lambda f: f["flow"])[
                delta["born_flow"] - 1
            ]["icolup"]
            for a, pair in enumerate(flow):
                for s, tag in enumerate(pair):
                    if tag == 0:
                        continue
                    b = next(
                        b for b, other in enumerate(flow) if b != a and tag in other
                    )
                    np.testing.assert_allclose(
                        s_lines[k, a, s], delta["starting"][a][b], rtol=RTOL, atol=atol
                    )
            checked += 1
    assert checked > 10


@pytest.mark.parametrize(
    "path", DELTA_FILES, ids=lambda path: os.path.basename(path)[:-5]
)
def test_probability_against_madfks(path, context, sudakov):
    """The probability of each leg and their product, the probability of
    compute_delta, at the connections and the sums of the PDFs of MadFKS."""
    data = reference(path)
    checked = 0
    for channel in data["channels"]:
        n = len(channel["fks_configurations"]["born_pdgs"])
        born_pdgs = channel["fks_configurations"]["born_pdgs"]
        rows, expected = [], []
        for point in channel["points"]:
            for delta in point.get("deltas", []):
                connections, counts, pdfs = leg_arrays(delta, n)
                product = 1.0
                for leg in delta["legs"]:
                    single = np.zeros_like(counts)
                    single[leg["leg"] - 1] = counts[leg["leg"] - 1]
                    rows.append((connections, single, pdfs))
                    expected.append(leg["probability"])
                    product *= leg["probability"]
                rows.append((connections, counts, pdfs))
                expected.append(delta["probne"])
                np.testing.assert_allclose(product, delta["probne"], rtol=1e-15)
        if not rows:
            continue

        def build(fb, connections, counts, pdfs):
            return [
                fb.mcatnlo_delta_probability(
                    connections,
                    counts,
                    pdfs,
                    ms.Value(list(born_pdgs)),
                    ms.Value(list(sudakov.scales)),
                    ms.Value(list(sudakov.masses)),
                    ms.Value(list(sudakov.values)),
                )
            ]

        (probability,) = run(
            build,
            [float_type(n, 2, 4), int_type(n), float_type(2, 4)],
            [F],
            [
                np.array([r[0] for r in rows]),
                np.array([r[1] for r in rows]),
                np.array([r[2] for r in rows]),
            ],
            context,
        )
        np.testing.assert_allclose(probability, expected, rtol=RTOL, atol=1e-15)
        checked += len(rows)
    assert checked > 10


@needs_outputs
@pytest.mark.parametrize(
    "path", DELTA_FILES, ids=lambda path: os.path.basename(path)[:-5]
)
def test_delta_against_madfks(path, sudakov):
    """MCatNLODelta, with the PDFs of madspace of the run, against the
    probability of every call of compute_delta."""
    from madgraph.mg7.nlo.core import Couplings

    from madspace.nlo.mcatnlo import mcatnlo_delta

    data = reference(path)
    run_card = data["run_card"]
    beams = (int(run_card["lpp1"]), int(run_card["lpp2"]))
    hadrons = beams != (0, 0)
    output = fks_output(process_name(path))
    # the globals of the PDFs of the run and of the Sudakov tables
    context = ms.Context(device=ms.cpu_device())
    pdf = None
    if hadrons:
        pdf = Couplings(
            os.path.join(output, "SubProcesses", "madspace_nlo"),
            run_card,
            data["param_card"],
            context,
        ).pdf
    sudakov.initialize_globals(context)
    deviations = []
    for channel in data["channels"]:
        rows = calls(channel)
        if not rows:
            continue
        fks = channel_data(channel)
        born_masses = masses(data["param_card"], fks["born_pdgs"])
        energy = float(run_card["ebeam1"]) + float(run_card["ebeam2"])
        born = ms.PhaseSpaceMapping(
            list(born_masses),
            energy,
            leptonic=not hadrons,
            mode=ms.PhaseSpaceMapping.TChannelMode.rambo,
        )
        mass = data["param_card"]["mass"]
        generator = mcatnlo_delta(
            born,
            fks,
            sudakov,
            pdf_grid=pdf,
            beams=beams,
            charm_mass=float(mass.get("4", 0.0)),
            bottom_mass=float(mass.get("5", 0.0)),
            max_jet_flavor=int(run_card.get("maxjetflavor", 4)),
            shower_scale_factor=float(run_card["shower_scale_factor"]),
            collider_energy=energy,
        )
        runtime = ms.FunctionRuntime(generator.function(), context)
        count = len(rows)
        probne, _, _, status = runtime(
            np.array([row["delta"]["p"] for row in rows]),
            np.array([row["born"] for row in rows]),
            np.array([row["delta"]["xbj"][0] for row in rows]),
            np.array([row["delta"]["xbj"][1] for row in rows]),
            np.array([row["index"] for row in rows], dtype=np.int32),
            np.array([row["delta"]["born_flow"] - 1 for row in rows], dtype=np.int32),
            np.array([side_of(row, fks) for row in rows], dtype=np.int32),
            np.ones(count),
            np.ones(count),
            np.array([row["scale_hard"] for row in rows]),
            np.full(count, 100.0),
        )
        np.testing.assert_array_equal(np.asarray(status), 0)
        expected = np.array([row["delta"]["probne"] for row in rows])
        probne = np.asarray(probne)
        if not hadrons:
            np.testing.assert_allclose(probne, expected, rtol=RTOL, atol=1e-15)
        deviations += list(np.abs(probne - expected) / np.maximum(expected, 1e-3))
    assert deviations
    assert np.median(deviations) < DENSITY_MEDIAN, np.median(deviations)
    assert max(deviations) < DENSITY_RTOL, max(deviations)


def scale_random(out, hard):
    """The random number of the hard scale of MCatNLOShowerScale that gives
    the hard scale hard between the ends of its damping in out, None outside
    of them (damping_inv: d = sqrt(r) / (sqrt(r) + sqrt(1 - r)))."""
    low, high = out["scale_min"][0], out["scale_max"][0]
    damped = (hard - low) / (high - low)
    if not 0 < damped < 1:
        return None
    ratio = damped / (1 - damped)
    return ratio**2 / (1 + ratio**2)


@needs_outputs
@pytest.mark.parametrize(
    "path", DELTA_FILES, ids=lambda path: os.path.basename(path)[:-5]
)
def test_integrand_against_madfks(path, context):
    """The weight lines of each FKS configuration of the integrand of
    MC@NLO-Delta (MCatNLOSubprocessIntegrand with mcatnlo_delta) at its
    event of MadFKS, with the hard scale of its S event."""
    from test_mcatnlo_integrand import (
        configuration_events,
        flow_random,
        madfks_lines,
        subprocess_integrand,
    )

    data = reference(path)
    run_card = data["run_card"]
    hadrons = (int(run_card["lpp1"]), int(run_card["lpp2"])) != (0, 0)
    rtol = LINES_DENSITY_RTOL if hadrons else LINES_RTOL
    output = fks_output(process_name(path))
    integrands, checked = {}, 0
    try:
        for channel in data["channels"]:
            key = channel["subprocess"]
            if key not in integrands:
                integrands[key] = subprocess_integrand(data, channel, output, context)
            integrand = integrands[key]
            assert integrand.delta
            leading = [flow["leading"] for flow in channel["born_flows"]]
            for point in channel["points"]:
                if point["rejected"] or not point["contributions"]:
                    continue
                _, theirs = madfks_lines(integrand, context, point, {})
                ichan = point["iconfig"] - 1
                found = configuration_events(integrand.mappings[ichan], point)
                generator = integrand.channel_integrand(ichan, context)
                runtime = ms.FunctionRuntime(generator.function(), context)
                names = list(generator.return_types().keys())
                hard = {
                    e["nFKS"] - 1: e["emsca_S_hard"]
                    for e in point.get("events", [])
                    if "emsca_S_hard" in e and e["fold"] == 1
                }

                def call(k, r):
                    out = runtime(
                        np.array([found[k][3]]),
                        np.full(1, flow_random(point, leading)),
                        np.full(1, r),
                        np.full(1, 0.25),
                        np.full(1, 0.5),
                        np.ones(1),
                        virtual_coefficients(generator, 1),
                        np.ones(1),
                    )
                    return dict(zip(names, (np.asarray(o) for o in out)))

                for k in sorted(set(found) & set(hard)):
                    reference_lines = theirs["lines"][k]
                    if not reference_lines.any():
                        continue
                    r = scale_random(call(k, 0.5), hard[k])
                    if r is None:
                        continue
                    out = call(k, r)
                    np.testing.assert_allclose(
                        out["scale_hard"][0], hard[k], rtol=1e-10
                    )
                    assert out["delta_status"][0, k] == 0
                    lines = out["lines"][0, k]
                    j = np.unravel_index(
                        np.abs(reference_lines).argmax(), reference_lines.shape
                    )
                    rho = lines[j] / reference_lines[j]
                    scale = abs(rho * reference_lines[j])
                    np.testing.assert_allclose(
                        lines, rho * reference_lines, rtol=0, atol=rtol * scale
                    )
                    checked += 1
    finally:
        for integrand in integrands.values():
            integrand.close()
    assert checked > 10
