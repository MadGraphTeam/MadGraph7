"""The UMAMI libraries of the Fortran provider (madgraph/mg7/nlo/libraries.py,
fks_provider_umami.cpp), called through MatrixElement, against the blocks that
the FKS driver takes from the provider (fks_blocks) at the kinematics of
FKSKinematics: random points of the first channel of every subprocess with
random FKS configurations. The blocks take the Born and the real with the
configuration of each point, the libraries with one configuration per spin leg
and per real matrix element (they have no FKS rows), and the provider evaluates
in the frame of the configuration. The libraries also boost the points to the
partonic frame themselves, whose rounding the reals near a singular limit
amplify, so all blocks agree to LAB_TOL. Where the points are in the partonic
frame already the reals and the virtual agree with the provider bit for bit.
The colour correlations come as the pairs of coloured Born legs, and the
coupling g_ew = e of the model gives the blocks as the provider has them,
g_ew = 1 without e. The values do not depend on the number of threads, each of
which has a worker process of its own, nor on a restart of a worker.

The runs are those of test_fks_cross_section.py, set up and not run, on the
aMC@NLO outputs of MADSPACE_FKS_OUTPUTS.
"""

import contextlib
import os
import subprocess
import tempfile

import numpy as np
import pytest
from fks_testing import fks_output
from madgraph.mg7.nlo.fks import FKSRun
from madgraph.mg7.nlo.libraries import ALPHA_S, ProviderLibraries
from madgraph.mg7.nlo.provider import (
    boost_z,
    fks_blocks,
    partonic_frame,
    transverse_square,
)
from test_fks_cross_section import reference

import madspace as ms

OUTPUTS = os.environ.get("MADSPACE_FKS_OUTPUTS")
pytestmark = pytest.mark.skipif(
    not OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
DATA = os.path.join(os.path.dirname(__file__), "test_data", "fks_cross_section")
# gluon mothers in the initial and final state (p p > t t~, e+ e- > j j j),
# photon mothers (p p > e+ e- [QED]), a 2 > 1 process and a decay
NAMES = ["pp_ttx", "epem_jjj", "pp_epem_qed", "pp_wp", "t_bw"]
POINTS = 48
# relative to the largest value of a block, for g_ew = 1 and for points in the
# frame of the lab
RTOL = 2e-15
LAB_TOL = 1e-9

ME = ms.MatrixElement


@contextlib.contextmanager
def fks_setup(name, own_cards=False):
    """The run of the driver on the output of a reference, or on an output
    with its own cards, set up, and closed afterwards with the processes of
    its providers."""
    if own_cards:
        output, cards = name, {}
    else:
        data = reference(os.path.join(DATA, f"{name}.json"))
        output = data["output"]
        cards = dict(run_card=data["run_card"], param_card=data["param_card"])
    run = FKSRun(
        fks_output(output),
        run_path=os.path.join(tempfile.gettempdir(), "madspace_fks_libraries", name),
        seed=4711,
        **cards,
    )
    run.setup()
    try:
        yield run
    finally:
        run.close()


@pytest.fixture(scope="module")
def context():
    # several threads, each with a worker process of its own
    return ms.Context(device=ms.cpu_device(), thread_count=4)


def kinematics(integrand, rng):
    """FKSKinematics and k_perp of the first channel at random points and
    configurations, and the renormalization scale of the Born."""
    x = rng.random((POINTS, integrand.dimension))
    fks_index = rng.integers(0, integrand.configuration_count, POINTS).astype(np.int32)
    out = integrand.kinematics[0](x, fks_index=fks_index)
    if integrand.resonance and "resonance_momentum" not in out:
        out["resonance_momentum"] = np.zeros((POINTS, 4))
    resonance = [out["resonance_momentum"]] if integrand.resonance else []
    kernels = integrand.kernels(
        out["collinear_momenta"],
        out["p_i_hat"],
        out["born_momenta"],
        *resonance,
        fks_index=fks_index,
    )
    ren_scale = integrand.born_scale(out["born_momenta"])["ren_scale"]
    return out, fks_index, kernels["k_perp"], ren_scale


def in_partonic_frame(momenta, incoming):
    """The momenta in the partonic frame, and the points where they are in it
    exactly, which the libraries take as they are."""
    momenta, _ = partonic_frame(momenta, incoming)
    if incoming == 1:
        return momenta, np.ones(len(momenta), dtype=bool)
    return momenta, momenta[:, 0, 3] + momenta[:, 1, 3] == 0


def call(context, api, inputs, outputs, *values):
    """The outputs of the library through MatrixElement, a list."""
    element = ME(api, inputs, outputs)
    result = ms.FunctionRuntime(element.function(), context)(*values)
    return [result] if len(outputs) == 1 else result


@contextlib.contextmanager
def refusal(capfd, message):
    """A call that a library refuses, with the reason on stderr."""
    capfd.readouterr()
    with pytest.raises(RuntimeError, match="unspecified error"):
        yield
    assert message in capfd.readouterr().err


def assert_close(ours, theirs, rtol=0.0):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    if rtol == 0:
        np.testing.assert_array_equal(ours, theirs)
    else:
        scale = np.abs(theirs).max() if theirs.size else 0.0
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=rtol * scale)


@pytest.mark.parametrize("name", NAMES)
def test_libraries_against_blocks(name, context):
    with fks_setup(name) as run:
        rng = np.random.default_rng(17)
        for integrand in run.integrands:
            provider = integrand.provider
            if integrand.user_scale:
                pytest.skip("the scale of the user is not a library")
            libraries = ProviderLibraries(provider, integrand.name)
            apis = libraries.add_to(context)
            out, fks_index, k_perp, ren_scale = kinematics(integrand, rng)
            blocks = fks_blocks(provider, out, fks_index, k_perp, ren_scale)
            b = libraries.born_orders

            # the Born at the points with a Born, the spin leg the mother of a
            # gluon or photon configuration
            valid = np.flatnonzero(np.asarray(out["born_weight"]) != 0)
            assert len(valid)
            born = np.asarray(out["born_momenta"])[valid]
            legs = np.full((len(valid), 2), -1, dtype=np.int32)
            for k, c in enumerate(fks_index[valid]):
                configuration = provider.configurations[c]
                i_fks, j_fks = configuration["i_fks"], configuration["j_fks"]
                leg = j_fks - 1 - (j_fks > i_fks)
                if leg in libraries.spin_configuration and configuration["ij_pdg"] in (
                    21,
                    22,
                ):
                    legs[k, 0] = leg
            vectors = np.zeros((len(valid), 2, 4))
            vectors[:, 0] = np.asarray(k_perp)[valid]
            g_ew = np.full(len(valid), libraries.e)
            born_inputs = [
                ME.momenta_in,
                ME.alpha_s_in,
                ME.g_ew_in,
                ME.spin_legs_in,
                ME.spin_vectors_in,
            ]
            # the colour correlations with two coloured legs at least
            born_outputs = [
                ME.squared_orders_out,
                ME.diagram_amp2_out,
                ME.spin_correlated_out,
            ]
            if libraries.has_color:
                born_outputs.append(ME.color_correlated_out)
            orders, amp2, spin, *color = call(
                context,
                apis["born"],
                born_inputs,
                born_outputs,
                born,
                np.full(len(valid), ALPHA_S),
                g_ew,
                legs,
                vectors,
            )
            assert_close(orders, blocks["born"][valid, :b], LAB_TOL)
            assert_close(amp2, blocks["amp2"][valid], LAB_TOL)
            # the pairs i < j of the coloured legs, zero without them
            colored = [
                leg for leg, r in enumerate(libraries.color_representations) if r != 1
            ]
            full = blocks["color_correlated"][valid]
            if libraries.has_color:
                pairs = np.stack(
                    [
                        full[:, :, a, c]
                        for k, a in enumerate(colored)
                        for c in colored[k + 1 :]
                    ],
                    axis=-1,
                )
                assert_close(color[0], pairs, LAB_TOL)
            else:
                assert (full == 0).all()
            spin = np.asarray(spin)
            spin_leg = legs[:, 0] >= 0
            assert (spin[~spin_leg] == 0).all()
            if spin_leg.any():
                mothers = born[spin_leg, legs[spin_leg, 0]]
                transverse = transverse_square(mothers, vectors[spin_leg, 0])
                # the provider gives B / 2 where k_perp has no transverse part
                has = transverse > 0
                assert_close(
                    spin[spin_leg][has],
                    blocks["spin_correlated"][valid][spin_leg][has, :b],
                    LAB_TOL,
                )

            # the reals of the events with a weight, per real matrix element
            events = np.flatnonzero(np.asarray(out["weight"]) != 0)
            real_me = np.array(
                [provider.configurations[c]["real_me"] - 1 for c in fks_index[events]]
            )
            for r in np.unique(real_me):
                points = events[real_me == r]

                def real(momenta):
                    return call(
                        context,
                        apis["reals"][r],
                        [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in],
                        [ME.squared_orders_out],
                        momenta,
                        np.full(len(momenta), ALPHA_S),
                        np.full(len(momenta), libraries.e),
                    )[0]

                momenta = np.asarray(out["momenta"])[points]
                assert_close(real(momenta), blocks["matrix_element"][points], LAB_TOL)
                momenta, exact = in_partonic_frame(momenta, provider.incoming)
                if exact.any():
                    configuration = libraries.real_configuration[r]
                    theirs = provider.real_orders(
                        momenta[exact], np.full(exact.sum(), configuration)
                    )
                    assert_close(real(momenta[exact]), theirs)

            # the virtual at the renormalization scale of the Born
            def virtual(momenta, scale):
                return call(
                    context,
                    apis["loop"],
                    [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in, ME.scale_in],
                    [ME.loop_out, ME.loop_return_code_out, ME.loop_accuracy_out],
                    momenta,
                    np.full(len(momenta), ALPHA_S),
                    np.full(len(momenta), libraries.e),
                    scale,
                )

            scale = np.asarray(ren_scale)[valid]
            loop, code, accuracy = virtual(born, scale)
            loop = np.asarray(loop)
            assert loop.shape == (len(valid), libraries.nlo_orders, 3)
            assert_close(loop[..., 0], blocks["virtual"][valid], LAB_TOL)
            # stable, some at higher precision only
            assert np.isin(np.asarray(code) // 100, (2, 3)).all()
            assert (np.asarray(accuracy) < 1e-3).all()
            momenta, exact = in_partonic_frame(born, provider.incoming)
            assert exact.any()
            loop, _, accuracy = virtual(momenta[exact], scale[exact])
            theirs, _ = provider.virtual(momenta[exact], scale[exact])
            positions = [provider.position(o) for o in provider.orders["nlo"]]
            for k, part in enumerate(("finite", "single", "double")):
                assert_close(np.asarray(loop)[..., k], theirs[part][:, positions])
            # that of the sum of the orders first
            accuracy = np.asarray(accuracy)
            assert accuracy.shape == (exact.sum(), libraries.nlo_orders + 1)
            assert_close(accuracy[:, 1:], theirs["accuracy"][:, positions])
            if libraries.nlo_orders == 1:
                np.testing.assert_allclose(accuracy[:, 0], accuracy[:, 1], rtol=1e-10)

            # g_ew = 1 gives the Born without its powers of e
            assert provider.qed_pos >= 0
            powers = np.array([o[provider.qed_pos] for o in provider.orders["born"]])
            (unit,) = call(
                context,
                apis["born"],
                born_inputs,
                [ME.squared_orders_out],
                born,
                np.full(len(valid), ALPHA_S),
                np.ones(len(valid)),
                legs,
                vectors,
            )
            assert_close(np.asarray(unit) * libraries.e**powers, orders, RTOL)


def born_and_loop(context, run, rng):
    """The Born with its colour correlations and the virtual of every
    subprocess at random points, a list of arrays."""
    values = []
    for integrand in run.integrands:
        libraries = ProviderLibraries(integrand.provider, integrand.name)
        apis = libraries.add_to(context)
        out, _, _, ren_scale = kinematics(integrand, rng)
        valid = np.flatnonzero(np.asarray(out["born_weight"]) != 0)
        inputs = [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in]
        arrays = (
            np.asarray(out["born_momenta"])[valid],
            np.full(len(valid), ALPHA_S),
            np.full(len(valid), libraries.e),
        )
        outputs = [ME.squared_orders_out, ME.diagram_amp2_out]
        if libraries.has_color:
            outputs.append(ME.color_correlated_out)

        def evaluate():
            scale = np.asarray(ren_scale)[valid]
            born = call(context, apis["born_plain"], inputs, outputs, *arrays)
            loop = call(
                context,
                apis["loop"],
                [*inputs, ME.scale_in],
                [ME.loop_out],
                *arrays,
                scale,
            )
            return [np.array(value) for value in (*born, *loop)]

        values += evaluate()
        # a worker that dies is replaced by one that gives the same values
        subprocess.run(["pkill", "-P", str(os.getpid()), "-f", "fks_provider worker"])
        for before, after in zip(values[-len(outputs) - 1 :], evaluate()):
            np.testing.assert_array_equal(before, after)
    return values


@pytest.mark.parametrize("name", ["epem_jjj", "pp_ttx"])
def test_threads(name):
    """The values of one thread and of several are the same bit for bit, also
    after the worker processes died."""
    results = []
    for threads in (1, 4):
        context = ms.Context(device=ms.cpu_device(), thread_count=threads)
        with fks_setup(name) as run:
            results.append(born_and_loop(context, run, np.random.default_rng(23)))
    for one, several in zip(*results):
        np.testing.assert_array_equal(one, several)


def child_processes():
    """The memory in kB of the child processes of this process by their pid, zombies
    included."""
    command = ["ps", "-A", "-o", "ppid=,pid=,rss="]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as ps:
        rows = [[int(value) for value in line.split()] for line in ps.stdout]
    return {
        pid: rss for parent, pid, rss in rows if parent == os.getpid() and pid != ps.pid
    }


@pytest.mark.parametrize("name", ["epem_jjj", "pp_epem"])
def test_close(name):
    """close ends the worker processes of the libraries, while their context lives
    on, and leaves no zombie. The libraries give the same values afterwards. The
    processes do not hold the table of the PDF (65 MB for nn23nlo)."""
    threads = 6
    context = ms.Context(device=ms.cpu_device(), thread_count=threads)
    with fks_setup(name) as run:
        calls = []
        for integrand in run.integrands:
            libraries = ProviderLibraries(integrand.provider, integrand.name)
            api = libraries.add_to(context)["born_plain"]
            out, _, _, _ = kinematics(integrand, np.random.default_rng(29))
            momenta = np.asarray(out["born_momenta"])
            momenta = momenta[np.asarray(out["born_weight"]) != 0]
            # enough points for every thread
            momenta = np.resize(momenta, (100 * threads, *momenta.shape[1:]))
            values = (
                momenta,
                np.full(len(momenta), ALPHA_S),
                np.full(len(momenta), libraries.e),
            )
            calls.append((libraries, api, values))

        def evaluate():
            inputs = [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in]
            return [
                np.array(call(context, api, inputs, [ME.squared_orders_out], *v)[0])
                for _, api, v in calls
            ]

        def close():
            for libraries, _, _ in calls:
                libraries.close()

        # those of other tests with the same output
        close()
        # the providers of the run have processes of their own
        others = child_processes().keys()
        first = evaluate()
        workers = child_processes()
        assert len(workers.keys() - others) >= len(calls)
        assert max(workers[pid] for pid in workers.keys() - others) < 45_000
        close()
        assert not child_processes().keys() - others
        for ours, theirs in zip(evaluate(), first):
            np.testing.assert_array_equal(ours, theirs)
        close()


@pytest.mark.parametrize("name, sampled", [("pp_ttxj", True), ("epem_jjj", False)])
def test_random_helicity(name, sampled, context):
    """The virtual with a random number for its helicity averages to the sum over
    helicities, with the double pole of the sum at each number, a multiple of the
    Born. Processes with few helicities take the sum at each number."""
    numbers = 500
    with fks_setup(name, own_cards=True) as run:
        integrand = next(i for i in run.integrands if "uux" in i.name)
        apis = integrand.libraries(context)
        out, _, _, ren_scale = kinematics(integrand, np.random.default_rng(31))
        points = np.flatnonzero(np.asarray(out["born_weight"]) != 0)[:3]
        momenta = np.asarray(out["born_momenta"])[points]
        scale = np.asarray(ren_scale)[points]

        def virtual(momenta, scale, *random):
            count = len(momenta)
            helicity = [ME.random_helicity_in] if random else []
            (loop,) = call(
                context,
                apis["loop"],
                [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in, ME.scale_in, *helicity],
                [ME.loop_out],
                momenta,
                np.full(count, ALPHA_S),
                np.full(count, integrand._libraries.e),
                scale,
                *random,
            )
            return np.asarray(loop)

        total = virtual(momenta, scale)
        random = np.tile((np.arange(numbers) + 0.5) / numbers, len(points))
        picked = virtual(
            np.repeat(momenta, numbers, axis=0), np.repeat(scale, numbers), random
        ).reshape(len(points), numbers, *total.shape[1:])
        if not sampled:
            np.testing.assert_array_equal(picked, np.repeat(total[:, None], numbers, 1))
            return
        np.testing.assert_allclose(
            picked[..., 2], np.repeat(total[:, None, :, 2], numbers, 1), rtol=1e-10
        )
        finite = picked[..., 0]
        # one value per helicity, constant over its interval of the numbers
        assert 10 <= len(np.unique(finite[0].sum(-1).round(10))) <= 32
        error = np.abs(finite.mean(1) - total[..., 0])
        assert (error <= 0.03 * np.abs(finite).max(1)).all()


def test_statistics(context):
    """The calls of the libraries are counted per block."""
    with fks_setup("epem_jjj") as run:
        integrand = run.integrands[0]
        libraries = ProviderLibraries(integrand.provider, integrand.name)
        before = libraries.statistics()
        apis = libraries.add_to(context)
        out, _, _, _ = kinematics(integrand, np.random.default_rng(29))
        valid = np.flatnonzero(np.asarray(out["born_weight"]) != 0)
        count = len(valid)
        call(
            context,
            apis["loop"],
            [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in, ME.scale_in],
            [ME.loop_out],
            np.asarray(out["born_momenta"])[valid],
            np.full(count, ALPHA_S),
            np.full(count, libraries.e),
            np.full(count, 91.188),
        )
        after = libraries.statistics()
        assert after["virtual"]["points"] == before["virtual"]["points"] + count
        status = after["virtual"]["status"]
        assert status["stable"] + status["rescued"] == count
        assert after["virtual"]["seconds"] > 0
        assert after["born"] == before["born"]


def test_extra_counterterm_library(context):
    """g u > u a [QCD QED]: the library of the Born a u > u a of the extra
    counterterm gives the columns of the Born inputs of the provider for the
    configurations with it, the Born and B_perp at the mother of the
    configuration, at g_ew = e."""
    with fks_setup("gu_ua_mix", own_cards=True) as run:
        integrand = run.integrands[0]
        provider = integrand.provider
        libraries = ProviderLibraries(provider, integrand.name)
        apis = libraries.add_to(context)
        assert len(apis["extras"]) == 1
        rng = np.random.default_rng(5)
        out, fks_index, k_perp, _ = kinematics(integrand, rng)
        extra = np.asarray(libraries.extra_indices())[fks_index] >= 0
        valid = np.flatnonzero((np.asarray(out["born_weight"]) != 0) & extra)
        assert len(valid) > 4
        born = np.asarray(out["born_momenta"])[valid]
        legs = np.full((len(valid), 2), -1, dtype=np.int32)
        legs[:, 0] = np.asarray(libraries.extra_spin_legs())[fks_index[valid]]
        vectors = np.zeros((len(valid), 2, 4))
        vectors[:, 0] = np.asarray(k_perp)[valid]
        ours = call(
            context,
            apis["extras"][0],
            [
                ME.momenta_in,
                ME.alpha_s_in,
                ME.g_ew_in,
                ME.spin_legs_in,
                ME.spin_vectors_in,
            ],
            [ME.squared_orders_out, ME.spin_correlated_out],
            born,
            np.full(len(valid), ALPHA_S),
            np.full(len(valid), libraries.e),
            legs,
            vectors,
        )
        b = len(provider.orders["born"])
        partonic, boost = partonic_frame(born, provider.incoming)
        direction = boost_z(np.asarray(k_perp)[valid][:, None], boost)[:, 0]
        plain, perp = provider.born_inputs(partonic, direction, fks_index[valid])
        assert np.abs(plain[:, b:]).max() > 0
        assert_close(ours[0], plain[:, b:], LAB_TOL)
        assert_close(ours[1], perp[:, b:], LAB_TOL)


def test_ew_sudakov_library(context, capfd):
    """With --ewsudakov the library of the blocks of the Sudakov
    approximation gives those of the provider per helicity combination at the
    Born, the interferences as real and imaginary parts, at g_ew = e only, and
    without --ewsudakov there is none."""
    with fks_setup("epem_ttx_sdk") as run:
        integrand = run.integrands[0]
        provider = integrand.provider
        libraries = ProviderLibraries(provider, integrand.name)
        apis = libraries.add_to(context)
        info = provider.ew_sudakov_info()
        assert apis["ew_sudakov"].helicity_count() == info["helicity_count"]
        assert apis["ew_sudakov"].ew_sudakov_interference_count() == max(
            info["interference_count"], 1
        )
        rng = np.random.default_rng(9)
        out, _, _, _ = kinematics(integrand, rng)
        valid = np.flatnonzero(np.asarray(out["born_weight"]) != 0)
        born = np.asarray(out["born_momenta"])[valid]
        count = len(valid)
        outputs = [
            ME.ew_sudakov_diagonal_out,
            ME.ew_sudakov_lo2_out,
            ME.ew_sudakov_derivatives_out,
            ME.ew_sudakov_interference_out,
        ]
        inputs = [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in]
        ours = call(
            context,
            apis["ew_sudakov"],
            inputs,
            outputs,
            born,
            np.full(count, ALPHA_S),
            np.full(count, libraries.e),
        )
        partonic, _ = partonic_frame(born, provider.incoming)
        theirs = provider.ew_sudakov(partonic, np.zeros(count, dtype=int))
        assert np.abs(theirs["diagonal"]).max() > 0
        assert_close(ours[0], theirs["diagonal"], LAB_TOL)
        assert_close(ours[1], theirs["lo2"], LAB_TOL)
        assert_close(ours[2], theirs["derivatives"], LAB_TOL)
        t = theirs["interference"].shape[2]
        assert_close(ours[3][:, :, :t, 0], theirs["interference"].real, LAB_TOL)
        assert_close(ours[3][:, :, :t, 1], theirs["interference"].imag, LAB_TOL)
        with refusal(capfd, "g_ew = e"):
            call(
                context,
                apis["ew_sudakov"],
                inputs,
                outputs,
                born,
                np.full(count, ALPHA_S),
                np.ones(count),
            )
    with fks_setup("pp_epem") as run:
        integrand = run.integrands[0]
        libraries = ProviderLibraries(integrand.provider, integrand.name)
        assert libraries.ew_sudakov is None
        assert libraries.add_to(context)["ew_sudakov"] is None


def test_scale_library(context):
    """The reference scale of the user through CustomFunction is that of
    the provider at the kinematics of the real process."""
    with fks_setup("pp_epem") as run:
        integrand = run.integrands[0]
        libraries = ProviderLibraries(integrand.provider, integrand.name)
        apis = libraries.add_to(context)
        rng = np.random.default_rng(6)
        out, _, _, _ = kinematics(integrand, rng)
        momenta = np.asarray(out["momenta"])
        n = integrand.provider.particle_count
        function = ms.CustomFunction(apis["scale"], ms.CustomFunction.scale, n)
        ours = ms.FunctionRuntime(function.function(), context)(momenta)
        theirs = integrand.provider.reference_scales(momenta)
        assert theirs.max() > 0
        for value in ours:
            assert_close(value, theirs, LAB_TOL)


def test_refusals(context, capfd):
    """Other couplings and spin legs the provider has no correlation for."""
    with fks_setup("pp_epem_qed") as run:
        integrand = next(i for i in run.integrands if "aa" not in i.name)
        libraries = ProviderLibraries(integrand.provider, integrand.name)
        apis = libraries.add_to(context)
        rng = np.random.default_rng(3)
        out, fks_index, k_perp, _ = kinematics(integrand, rng)
        valid = np.flatnonzero(np.asarray(out["born_weight"]) != 0)[:2]
        born = np.asarray(out["born_momenta"])[valid]
        inputs = [
            ME.momenta_in,
            ME.alpha_s_in,
            ME.g_ew_in,
            ME.spin_legs_in,
            ME.spin_vectors_in,
        ]
        g_ew = np.full(2, libraries.e)
        outputs = [ME.squared_orders_out]
        legs = np.full((len(valid), 2), -1, dtype=np.int32)
        vectors = np.zeros((len(valid), 2, 4))
        with refusal(capfd, "g_s = 1"):
            call(
                context,
                apis["born"],
                inputs,
                outputs,
                born,
                np.full(2, 0.118),
                g_ew,
                legs,
                vectors,
            )
        # a final-state lepton is the mother of no gluon or photon configuration
        legs[:, 0] = 2
        with refusal(capfd, "no spin correlation of leg 2"):
            call(
                context,
                apis["born"],
                inputs,
                outputs,
                born,
                np.full(2, ALPHA_S),
                g_ew,
                legs,
                vectors,
            )
        legs[:, 0], legs[:, 1] = -1, 0
        with refusal(capfd, "one spin leg at most"):
            call(
                context,
                apis["born"],
                inputs,
                outputs,
                born,
                np.full(2, ALPHA_S),
                g_ew,
                legs,
                vectors,
            )


def test_color_representations():
    """The signed colour representations of the Born legs in the physical leg
    order, 3 for a quark and -3 for an antiquark, incoming or outgoing."""
    with fks_setup("pp_ttx") as run:
        for integrand in run.integrands:
            libraries = ProviderLibraries(integrand.provider, integrand.name)
            pdgs = integrand.provider.fks_configurations["born_pdgs"]
            expected = [8 if pdg == 21 else 3 if 0 < pdg <= 6 else -3 for pdg in pdgs]
            assert libraries.color_representations == expected
            assert libraries.has_color
