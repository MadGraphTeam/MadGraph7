"""The Born and the reals of an NLO output with C++ matrix elements (output
--me_exporter=mg7 of MadGraph), whose libraries of MadMatrix the driver takes in place
of those of the Fortran provider (madgraph/mg7/nlo/madmatrix.py), and its virtual in C++
behind the provider, against the output of the same process with Fortran matrix
elements: at points of every subprocess and channel, and the cross sections of runs with
the same random numbers.

Beside <name> in MADSPACE_FKS_OUTPUTS, whose flavors are not merged, <name>_mg7 is such
an output of the same process after set nlo_flavor_grouping False, <name>_grouped one
with merged flavors, whose flavor classes are the subprocesses of the others, and
<name>_grouped_fortran the same with Fortran matrix elements (output mcatnlo_fortran).
Every test runs in a process of its own, since the libraries of two outputs of the same
model have a common library of the same name, of which a process loads only one."""

import concurrent.futures
import contextlib
import json
import multiprocessing
import os
import subprocess
import tempfile
import threading

import numpy as np
import pytest
from fks_testing import fks_output
from madgraph.mg7.nlo.cs import CSRun
from madgraph.mg7.nlo.fks import FKSRun
from madgraph.mg7.nlo.libraries import ALPHA_S, BORNS
from madgraph.mg7.nlo.madmatrix import madmatrix_libraries
from madgraph.mg7.nlo.mcatnlo import MCatNLORun
from test_fks_provider_libraries import kinematics

import madspace as ms

OUTPUTS = os.environ.get("MADSPACE_FKS_OUTPUTS")
pytestmark = pytest.mark.skipif(
    not OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
DATA = os.path.join(os.path.dirname(__file__), "test_data", "fks_cross_section")
NAMES = [
    ("pp_ttx", "mg7"),
    ("epem_jjj", "mg7"),
    ("pp_ttx", "grouped"),
    ("epem_jjj", "grouped"),
    ("pp_epem", "grouped"),
    ("epem_jjj", "grouped_fortran"),
    ("pp_epem", "grouped_fortran"),
]
ME = ms.MatrixElement


def in_own_process(function, name, kind, *arguments):
    """function(name, kind, *arguments) in a new process, whose exceptions it raises."""
    for output in (name, f"{name}_{kind}"):
        fks_output(output)
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=spawn) as pool:
        pool.submit(function, name, kind, *arguments).result()


@contextlib.contextmanager
def runs(name, kind, run_class=FKSRun, run_card=None, **options):
    """The runs on the output <name>_<kind> and on <name>, with the cards of the
    reference of the cross section."""
    outputs = [fks_output(f"{name}_{kind}"), fks_output(name)]
    with open(os.path.join(DATA, f"{name}.json")) as f:
        data = json.load(f)
    result = []
    try:
        for output in outputs:
            path = os.path.join(
                tempfile.gettempdir(),
                "madspace_fks_madmatrix",
                os.path.basename(output),
            )
            result.append(
                run_class(
                    output,
                    run_card={**data["run_card"], **(run_card or {})},
                    param_card=data["param_card"],
                    run_path=path,
                    seed=4711,
                    **options,
                )
            )
        yield result
    finally:
        for run in result:
            run.close()


def assert_close(ours, theirs, rtol):
    """Equal to rtol relative to the largest value of each column."""
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    scale = np.abs(theirs).max(0, keepdims=True)
    assert (np.abs(ours - theirs) <= rtol * scale).all()


def fractions(values):
    values = np.asarray(values)
    return values / values.sum(-1, keepdims=True)


def flavors_of(flavors):
    return tuple(sorted(tuple(flavor) for flavor in flavors))


def paired_integrands(ours, theirs):
    """The integrands of two outputs with the same flavors of the Born, in the order of
    the second."""
    by_flavors = {flavors_of(i.configurations["born_flavors"]): i for i in ours}
    assert len(by_flavors) == len(ours) == len(theirs)
    return [
        (by_flavors[flavors_of(i.configurations["born_flavors"])], i) for i in theirs
    ]


def configurations_of(integrand):
    """The FKS configurations of an integrand in an order of their own, with the flavors
    of the real emission in place of the number of its matrix element, and the mother
    as a quark (0) or its PDG code."""
    data = integrand.configurations
    result = []
    for c in data["configurations"]:
        entry = {
            key: c[key]
            for key in (
                "i_fks",
                "j_fks",
                "need_color_links",
                "need_charge_links",
                "splitting_type",
                "extra_cnt_index",
                "real_colors",
                "real_tags",
                "fks_j_from_i",
            )
        }
        entry["mother"] = 0 if abs(c["ij_pdg"]) < 7 else c["ij_pdg"]
        entry["flavors"] = flavors_of(data["real_flavors"][c["real_me"] - 1])
        result.append(entry)
    return sorted(result, key=repr)


def compare_matrix_elements(name, kind):
    context = ms.Context(device=ms.cpu_device(), thread_count=2)
    with runs(name, kind) as (cpp, fortran):
        for run in (cpp, fortran):
            run.setup()
        for ours, theirs in paired_integrands(cpp.integrands, fortran.integrands):
            if kind == "mg7":
                assert ours.name == theirs.name
            assert configurations_of(ours) == configurations_of(theirs)
            assert ours.channel_count == theirs.channel_count
            assert not madmatrix_libraries(theirs.provider, theirs.name)
            paths = madmatrix_libraries(ours.provider, ours.name)
            apis = [i.libraries(context) for i in (ours, theirs)]
            libraries = [i._libraries for i in (ours, theirs)]
            if kind == "grouped_fortran":
                assert not paths
            else:
                assert set(paths) == {
                    "born",
                    *(f"real_{r}" for r in range(libraries[1].real_count)),
                }
                assert all(apis[0][born] is apis[0]["born"] for born in BORNS)
            out, _, _, ren_scale = kinematics(theirs, np.random.default_rng(23))

            def evaluate(api, inputs, outputs, momenta, *values, **options):
                fixed = [np.full(len(momenta), v) for v in (ALPHA_S, libraries[1].e)]
                element = ME(
                    api,
                    [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in, *inputs],
                    outputs,
                    **options,
                )
                function = ms.FunctionRuntime(element.function(), context)
                result = function(momenta, *fixed, *values)
                result = result if len(outputs) > 1 else [result]
                return [np.asarray(value) for value in result]

            # the Born with the spin correlation of each leg, for a vector orthogonal to
            # it with a part along its momentum
            points = np.flatnonzero(np.asarray(out["born_weight"]) != 0)
            momenta = np.asarray(out["born_momenta"])[points]
            rng = np.random.default_rng(3)
            legs = np.full((len(points), 2), -1, dtype=np.int32)
            legs[:, 0] = rng.choice([-1, *libraries[1].spin_configuration], len(points))
            vectors = np.zeros((len(points), 2, 4))
            vectors[:, 0, 1:] = rng.normal(size=(len(points), 3))
            mothers = momenta[np.arange(len(points)), legs[:, 0]]
            vectors[:, 0, 0] = (vectors[:, 0, 1:] * mothers[:, 1:]).sum(-1) / mothers[
                :, 0
            ]
            outputs = [
                ME.squared_orders_out,
                ME.spin_correlated_out,
                ME.color_correlated_out,
                ME.diagram_amp2_out,
                ME.color_flow_weights_out,
            ]
            spin = [ME.spin_legs_in, ME.spin_vectors_in]
            born, reference = (
                evaluate(
                    a["born_mcatnlo"],
                    spin,
                    outputs,
                    momenta,
                    legs,
                    vectors,
                    **library.born_options,
                )
                for a, library in zip(apis, libraries)
            )
            for ours_k, theirs_k in zip(born[:3], reference[:3]):
                assert_close(ours_k, theirs_k, 1e-9)
            if libraries[1].spin_configuration:
                assert (reference[1][legs[:, 0] >= 0] > 0).any()
            # MadMatrix normalizes amp2, only their ratios count
            for ours_k, theirs_k in zip(born[3:], reference[3:]):
                assert_close(fractions(ours_k), fractions(theirs_k), 1e-9)

            events = np.flatnonzero(np.asarray(out["weight"]) != 0)
            real_momenta = np.asarray(out["momenta"])[events]
            # the reals by their flavors
            reals = [
                {
                    flavors_of(flavors): (api, options)
                    for flavors, api, options in zip(
                        integrand.configurations["real_flavors"],
                        a["reals"],
                        library.real_options,
                        strict=True,
                    )
                }
                for integrand, a, library in zip((ours, theirs), apis, libraries)
            ]
            assert set(reals[0]) == set(reals[1])
            for flavors in reals[1]:
                (value,), (expected,) = (
                    evaluate(
                        real[flavors][0],
                        [],
                        [ME.squared_orders_out],
                        real_momenta,
                        **real[flavors][1],
                    )
                    for real in reals
                )
                assert_close(value, expected, 1e-8)
            scale = np.asarray(ren_scale)[points]
            loops = [
                evaluate(a["loop"], [ME.scale_in], [ME.loop_out], momenta, scale)[0]
                for a in apis
            ]
            assert_close(*loops, 1e-6)
            # the calls are in the statistics of the subprocess
            calls = ours.matrix_element_calls()
            assert calls["real"]["points"] == len(events) * len(apis[0]["reals"])
            assert calls["born"]["points"] >= len(points)


@pytest.mark.parametrize("name, kind", NAMES)
def test_matrix_elements(name, kind):
    in_own_process(compare_matrix_elements, name, kind)


def compare_batches(name, kind):
    context = ms.Context(device=ms.cpu_device(), thread_count=1)
    rng = np.random.default_rng(5)
    with runs(name, kind) as (run, _):
        run.setup()
        for integrand in run.integrands:
            api = integrand.libraries(context)["loop"]
            out, _, _, ren_scale = kinematics(integrand, np.random.default_rng(23))
            points = np.flatnonzero(np.asarray(out["born_weight"]) != 0)[:40]
            momenta = np.asarray(out["born_momenta"])[points]
            fixed = [np.full(len(points), v) for v in (ALPHA_S, integrand._libraries.e)]
            arguments = [momenta, *fixed, np.asarray(ren_scale)[points]]
            inputs = [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in, ME.scale_in]
            outputs = [ME.loop_out, ME.loop_return_code_out]
            for helicity in ([], [rng.random(len(points))]):
                element = ME(
                    api, inputs + [ME.random_helicity_in][: len(helicity)], outputs
                )
                function = ms.FunctionRuntime(element.function(), context)

                def evaluate(size):
                    parts = [
                        function(*(a[k : k + size] for a in arguments + helicity))
                        for k in range(0, len(points), size)
                    ]
                    return [
                        np.concatenate([np.asarray(p) for p in q]) for q in zip(*parts)
                    ]

                single = evaluate(1)
                assert np.isin(single[1] // 100, (2, 3)).all()
                for size in (7, len(points)):
                    for value, expected in zip(evaluate(size), single):
                        np.testing.assert_array_equal(value, expected)
                # a worker that dies meanwhile is replaced by one that evaluates one
                # point after the other
                kill = ["pkill", "-P", str(os.getpid()), "-f", "fks_provider worker"]
                timer = threading.Timer(0.01, subprocess.run, [kill])
                timer.start()
                together = evaluate(len(points))
                timer.join()
                for value, expected in zip(together, single):
                    np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("name, kind", NAMES)
def test_virtual_batches(name, kind):
    """The virtuals of a call, which the library evaluates together, have the bits of
    those of one call per point."""
    in_own_process(compare_batches, name, kind)


def compare_cross_sections(name, kind, run_class):
    options = dict(
        accuracy=0.0, grid_points=1000, grid_iterations=2, points=1000, max_iterations=1
    )
    if run_class is MCatNLORun:
        options["run_card"] = dict(parton_shower="PYTHIA8")
    with runs(name, kind, run_class, **options) as (cpp, fortran):
        ours, theirs = (run.run() for run in (cpp, fortran))
    if run_class is not MCatNLORun:
        ours, theirs = ours["nlo"], theirs["nlo"]
    # up to single points that rounding moves over a cut
    assert theirs["sigma"] > 0
    assert abs(ours["sigma"] - theirs["sigma"]) < 0.1 * theirs["error"]
    assert abs(ours["error"] / theirs["error"] - 1) < 1e-2


@pytest.mark.parametrize("name, kind", NAMES)
@pytest.mark.parametrize("run_class", [FKSRun, CSRun, MCatNLORun])
def test_cross_section(name, kind, run_class):
    """The same random numbers give the same cross section."""
    if kind != "mg7" and name != "epem_jjj":
        pytest.skip("other subprocesses first, so other random numbers")
    in_own_process(compare_cross_sections, name, kind, run_class)
