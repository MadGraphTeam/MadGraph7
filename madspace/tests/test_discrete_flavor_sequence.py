"""DiscreteFlavorSequence: flavours sampled as initial state, quark lines,
pattern, slots and rank along a prefix tree.

- The density sums to one over the flavours, and the forward det is 1 / q.
- Untrained it is the flat flavour prior, with the floors their mixture.
- It agrees with an untrained DiscreteFlavorLevels without floors.
- The flavours are drawn with their density, in training mode with the
  tempered one.
- The joint floor holds for any parameters.
- Every network gets a gradient from the inverse.
- In an Integrand, training stores what the inverse needs instead of the
  per-flavour prior, and adaptive_prob is the density of IntegrandProbability.

The step paths come from madgraph.mg7.flavor_sequence on a pp > 3j and a
pp > 4j [amplicol] subprocess (test_data/flavor_sequence/steps.json).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from madspace_testing import generator, new_context, rand, randint, randn

import madspace as ms
from madspace.torch import FunctionModule

pytestmark = pytest.mark.cpu_only

DATA = json.loads(
    (Path(__file__).parent / "test_data" / "flavor_sequence" / "steps.json").read_text()
)
KEYS = [
    "flavor_steps",
    "step_kinds",
    "step_types",
    "step_anchors",
    "flavor_weights",
    "initial_types",
    "token_count",
    "ring_order",
    "incoming_count",
    "leg_count",
]
NO_FLOORS = dict(floor_prior=0.0, floor_class=0.0, train_temper=0.0)
_prefix_count = 0


def sequence(case, context, **options):
    global _prefix_count
    _prefix_count += 1
    sampler = ms.DiscreteFlavorSequence(
        **{key: DATA[case][key] for key in KEYS},
        prefix=f"test_flavor_sequence{_prefix_count}",
        **options,
    )
    sampler.initialize_globals(context, 1)
    return sampler


def randomize(context, function, scale, seed, skip=()):
    gen = generator(seed)
    for name, _ in function.globals:
        if not context.global_requires_grad(name) or any(s in name for s in skip):
            continue
        param = context.get_global(name).torch()
        param += scale * randn(param.shape, generator=gen, dtype=param.dtype)


def conditions(case, n, seed, zero_prior_rows=0):
    """Momenta, momentum fractions and initial-state priors."""
    g = generator(seed)
    legs = DATA[case]["leg_count"]
    initials = len(DATA[case]["initial_types"])
    x = 0.01 + 0.8 * rand((n, 2), generator=g, dtype=torch.float64)
    momenta = torch.zeros((n, legs, 4), dtype=torch.float64)
    momenta[:, 0, 0] = momenta[:, 0, 3] = 6500.0 * x[:, 0]
    momenta[:, 1, 0] = 6500.0 * x[:, 1]
    momenta[:, 1, 3] = -6500.0 * x[:, 1]
    p = 300.0 * randn((n, legs - 2, 3), generator=g, dtype=torch.float64)
    momenta[:, 2:, 1:] = p
    momenta[:, 2:, 0] = p.norm(dim=2)
    prior = rand((n, initials), generator=g, dtype=torch.float64) + 0.02
    prior[:zero_prior_rows] = 0.0
    return momenta, x, prior


class Evaluator:
    """Forward (index, det) at random numbers and inverse density at flavours."""

    def __init__(self, sampler, context, training=False):
        legs, initials = sampler.leg_count(), sampler.initial_count()
        fb = ms.FunctionBuilder(
            ms.NamedTypes(
                [
                    ("r", ms.batch_float),
                    ("momenta", ms.batch_four_vec_array(legs)),
                    ("x", ms.batch_float_array(2)),
                    ("prior", ms.batch_float_array(initials)),
                    ("flavor", ms.batch_int),
                ]
            ),
            ms.NamedTypes(
                [
                    ("index", ms.batch_int),
                    ("det", ms.batch_float),
                    ("prob", ms.batch_float),
                ]
            ),
        )
        cond = [fb.input(1), fb.input(2), fb.input(3)]
        forward = sampler.build_forward_sample(fb, [fb.input(0)], cond, training)
        fb.output(0, forward[0])
        fb.output(1, forward["det"])
        fb.output(2, sampler.build_inverse(fb, [fb.input(4)], cond)["det"])
        self.function = fb.function()
        self.runtime = ms.FunctionRuntime(self.function, context)

    def __call__(self, r, momenta, x, prior, flavor):
        return [
            torch.from_dlpack(t)
            for t in self.runtime.call([r, momenta, x, prior, flavor])
        ]

    def all_flavors(self, momenta, x, prior, count):
        """q(f | x) for every flavour, shape (batch, count)."""
        n = len(x)
        rep = lambda t: t.repeat_interleave(count, dim=0).contiguous()
        flavors = torch.arange(count, dtype=torch.int32).repeat(n)
        _, _, prob = self(
            torch.full((n * count,), 0.5, dtype=torch.float64),
            rep(momenta),
            rep(x),
            rep(prior),
            flavors,
        )
        return prob.reshape(n, count)


def flat_prior(case, prior):
    """pi(f | x): the initial-state prior times the flavour weights; case is a
    key of DATA or a dict of steps."""
    data = DATA[case] if isinstance(case, str) else case
    steps = data["flavor_steps"]
    initial = torch.tensor([path[0] for path in steps])
    weights = torch.tensor(data["flavor_weights"], dtype=torch.float64)
    pi = prior[:, initial] * weights
    return pi / pi.sum(dim=1, keepdim=True)


def class_prior(case, prior):
    """pi_cls(f | x) = u_L pi(f | x) / pi(L | x), u uniform over possible L."""
    pi = flat_prior(case, prior)
    data = DATA[case] if isinstance(case, str) else case
    lines = torch.tensor([path[1] for path in data["flavor_steps"]])
    per_line = torch.zeros((len(prior), int(lines.max()) + 1), dtype=torch.float64)
    per_line.index_add_(1, lines, pi)
    possible = (per_line > 0).double()
    u = possible / possible.sum(dim=1, keepdim=True)
    return u[:, lines] * pi / per_line[:, lines], u[:, lines] / per_line[:, lines]


def random_inputs(case, n, seed, **kwargs):
    momenta, x, prior = conditions(case, n, seed, **kwargs)
    g = generator(seed + 100)
    r = rand(n, generator=g, dtype=torch.float64)
    count = len(DATA[case]["flavor_steps"])
    flavors = randint(0, count, (n,), generator=g, dtype=torch.int32)
    return r, momenta, x, prior, flavors


@pytest.mark.parametrize("case", ["3j", "4j"])
def test_untrained_without_floors_is_the_flat_prior(case):
    context = new_context()
    evaluate = Evaluator(sequence(case, context, **NO_FLOORS), context)
    r, momenta, x, prior, flavors = random_inputs(case, 3000, 1)
    index, det, prob = evaluate(r, momenta, x, prior, flavors)
    pi = flat_prior(case, prior)
    rows = torch.arange(len(r))
    torch.testing.assert_close(prob, pi[rows, flavors.long()], rtol=1e-12, atol=0.0)
    torch.testing.assert_close(1.0 / det, pi[rows, index.long()], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("case", ["3j", "4j"])
def test_untrained_with_floors_is_their_mixture(case):
    context = new_context()
    evaluate = Evaluator(sequence(case, context), context)
    r, momenta, x, prior, flavors = random_inputs(case, 3000, 2)
    _, _, prob = evaluate(r, momenta, x, prior, flavors)
    pi = flat_prior(case, prior)
    pi_cls, _ = class_prior(case, prior)
    expected = 0.98 * pi + 0.02 * pi_cls
    rows = torch.arange(len(r))
    torch.testing.assert_close(
        prob, expected[rows, flavors.long()], rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("case", ["3j", "4j"])
@pytest.mark.parametrize(
    "options",
    [NO_FLOORS, {}, {"features": ms.DiscreteFlavorSequence.FeatureMode.none}],
    ids=["no_floors", "floors", "x_only"],
)
def test_trained_density_is_normalized_and_forward_matches_inverse(case, options):
    context = new_context()
    sampler = sequence(case, context, **options)
    evaluate = Evaluator(sampler, context)
    randomize(context, evaluate.function, 0.5, 3)
    count = sampler.flavor_count()
    r, momenta, x, prior, _ = random_inputs(case, 40, 4, zero_prior_rows=2)
    q = evaluate.all_flavors(momenta, x, prior, count)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q.sum(dim=1), torch.ones(len(x), dtype=torch.float64))
    r, momenta, x, prior, _ = random_inputs(case, 3000, 5)
    index, det, _ = evaluate(
        r, momenta, x, prior, torch.zeros_like(r, dtype=torch.int32)
    )
    _, _, prob = evaluate(r, momenta, x, prior, index)
    torch.testing.assert_close(det * prob, torch.ones_like(det), rtol=1e-12, atol=0.0)


def test_training_draws_from_the_tempered_mixture():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context, train_temper=0.3)
    evaluate = Evaluator(sampler, context, training=True)
    randomize(context, evaluate.function, 0.5, 6)
    r, momenta, x, prior, _ = random_inputs(case, 3000, 7)
    index, det, _ = evaluate(
        r, momenta, x, prior, torch.zeros_like(r, dtype=torch.int32)
    )
    _, _, prob = evaluate(r, momenta, x, prior, index)
    pi_cls, _ = class_prior(case, prior)
    rows = torch.arange(len(r))
    q_train = 0.7 * prob + 0.3 * pi_cls[rows, index.long()]
    torch.testing.assert_close(
        det * q_train, torch.ones_like(det), rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("training", [False, True])
def test_flavors_follow_their_density(training):
    case, n = "3j", 200_000
    context = new_context()
    sampler = sequence(case, context, floor_class=0.2, train_temper=0.3)
    evaluate = Evaluator(sampler, context, training=training)
    randomize(context, evaluate.function, 0.5, 8)
    momenta, x, prior = conditions(case, 1, 9)
    count = sampler.flavor_count()
    q = evaluate.all_flavors(momenta, x, prior, count)[0]
    if training:
        pi_cls, _ = class_prior(case, prior)
        q = 0.7 * q + 0.3 * pi_cls[0]
    expand = lambda t: t.expand(n, *t.shape[1:]).contiguous()
    r = rand(n, generator=generator(10), dtype=torch.float64)
    index, _, _ = evaluate(
        r, expand(momenta), expand(x), expand(prior), torch.zeros(n, dtype=torch.int32)
    )
    counts = torch.bincount(index.long(), minlength=count).double()
    expected = n * q
    chi2 = ((counts - expected) ** 2 / expected).sum().item()
    assert chi2 < count + 5 * (2 * count) ** 0.5


def test_floor_holds_for_any_parameters():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context)
    evaluate = Evaluator(sampler, context)
    randomize(context, evaluate.function, 30.0, 11)
    momenta, x, prior = conditions(case, 30, 12)
    q = evaluate.all_flavors(momenta, x, prior, sampler.flavor_count())
    pi = flat_prior(case, prior)
    _, ratio = class_prior(case, prior)
    bound = (0.03 + 0.02 * ratio) * pi
    assert torch.all(q >= bound * (1 - 1e-12))
    # the logits are bounded: q differs from the prior
    assert (q / pi).max() > 1.5


def test_agrees_with_untrained_levels():
    case = "4j"
    context = new_context()
    seq = sequence(case, context, **NO_FLOORS)
    steps = DATA[case]["flavor_steps"]
    contents = {}
    initials = [path[0] for path in steps]
    content_ids = [
        contents.setdefault(tuple(path[:3]), len(contents)) for path in steps
    ]
    levels = ms.DiscreteFlavorLevels(
        initials, content_ids, DATA[case]["flavor_weights"], "test_seq_levels", 3
    )
    levels.initialize_globals(context, 1)
    r, momenta, x, prior, flavors = random_inputs(case, 2000, 13)
    _, _, prob = Evaluator(seq, context)(r, momenta, x, prior, flavors)
    count = len(steps)
    weights = torch.tensor(DATA[case]["flavor_weights"], dtype=torch.float64)
    pdf_prior = prior[:, torch.tensor(initials)] * weights
    fb = ms.FunctionBuilder(
        ms.NamedTypes(
            [
                ("condition", ms.batch_float_array(3)),
                ("prior", ms.batch_float_array(count)),
                ("flavor", ms.batch_int),
            ]
        ),
        ms.NamedTypes([("prob", ms.batch_float)]),
    )
    fb.output(
        0, levels.build_inverse(fb, [fb.input(2)], [fb.input(0), fb.input(1)])["det"]
    )
    (levels_prob,) = (
        torch.from_dlpack(t)
        for t in ms.FunctionRuntime(fb.function(), context).call(
            [x[:, :1].repeat(1, 3).contiguous(), pdf_prior.contiguous(), flavors]
        )
    )
    torch.testing.assert_close(prob, levels_prob, rtol=1e-12, atol=0.0)


def gradients(case, context, sampler, flavors, seed):
    evaluate = Evaluator(sampler, context)
    randomize(context, evaluate.function, 0.3, seed)
    legs, initials = sampler.leg_count(), sampler.initial_count()
    fb = ms.FunctionBuilder(
        ms.NamedTypes(
            [
                ("momenta", ms.batch_four_vec_array(legs)),
                ("x", ms.batch_float_array(2)),
                ("prior", ms.batch_float_array(initials)),
                ("flavor", ms.batch_int),
            ]
        ),
        ms.NamedTypes([("prob", ms.batch_float)]),
    )
    cond = [fb.input(0), fb.input(1), fb.input(2)]
    fb.output(0, sampler.build_inverse(fb, [fb.input(3)], cond)["det"])
    module = FunctionModule(fb.function(), context)
    momenta, x, prior = conditions(case, len(flavors), seed + 1)

    def loss():
        return -torch.log(module(momenta, x, prior, flavors)[0]).sum()

    module.zero_grad()
    loss().backward()
    return module, loss


def test_every_network_gets_a_gradient():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context)
    count = sampler.flavor_count()
    flavors = torch.arange(count, dtype=torch.int32).repeat(4)
    module, loss = gradients(case, context, sampler, flavors, 14)
    grads = {}
    for name, param in module.global_params.items():
        if param.requires_grad:
            net = name.split(":")[1].split("_")[0]
            grads[net] = grads.get(net, 0.0) + float(param.grad.abs().sum())
            assert torch.isfinite(param.grad).all()
    assert set(grads) == {"legs", "initial", "lines", "pattern", "pointer"}
    assert all(g > 0 for g in grads.values()), grads
    # finite differences on a few parameters
    with torch.no_grad():
        for name in list(module.global_params)[
            :: max(1, len(module.global_params) // 3)
        ]:
            param = module.global_params[name]
            if not param.requires_grad:
                continue
            index = tuple(int(i) for i in torch.nonzero(param.grad.abs() > 0)[0])
            h = 1e-6
            param[index] += h
            up = loss().item()
            param[index] -= 2 * h
            down = loss().item()
            param[index] += h
            numeric = (up - down) / (2 * h)
            assert numeric == pytest.approx(
                param.grad[index].item(), rel=1e-4, abs=1e-6
            )


def test_pointer_gradient_only_from_quark_lines():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context)
    no_lines = [f for f, path in enumerate(DATA[case]["flavor_steps"]) if path[1] == 0]
    flavors = torch.tensor(no_lines * 8, dtype=torch.int32)
    module, _ = gradients(case, context, sampler, flavors, 15)
    for name, param in module.global_params.items():
        if "pointer_" in name:
            assert float(param.grad.abs().sum()) == 0.0


def test_frozen_pointers_keep_their_prior():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context, learn_pointers=False, **NO_FLOORS)
    evaluate = Evaluator(sampler, context)
    assert not any("pointer_" in name for name, _ in evaluate.function.globals)
    with pytest.raises(Exception):
        sequence(case, context, bound_pointer=0.0)


def test_degenerate_inputs_stay_finite():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context)
    evaluate = Evaluator(sampler, context, training=True)
    randomize(context, evaluate.function, 0.5, 16)
    r, momenta, x, prior, flavors = random_inputs(case, 500, 17, zero_prior_rows=50)
    momenta[50:100] = 0.0
    x[50:100] = 0.5
    index, det, prob = evaluate(r, momenta, x, prior, flavors)
    assert torch.isfinite(det).all() and torch.isfinite(prob).all()
    assert (prob > 0).all()
    assert ((index >= 0) & (index < sampler.flavor_count())).all()


def test_globals_round_trip():
    case = "3j"
    context = new_context()
    sampler = sequence(case, context)
    evaluate = Evaluator(sampler, context)
    randomize(context, evaluate.function, 0.5, 18)
    r, momenta, x, prior, flavors = random_inputs(case, 1000, 19)
    _, _, prob = evaluate(r, momenta, x, prior, flavors)
    other = new_context()
    other.copy_globals_from(context)
    _, _, prob_other = Evaluator(sampler, other)(r, momenta, x, prior, flavors)
    torch.testing.assert_close(prob, prob_other, rtol=0.0, atol=0.0)
    # set up again in the same context
    sampler.initialize_globals(context, 1)


def test_pointer_nodes_share_their_states():
    case = "4j"
    context = new_context()
    sampler = sequence(case, context)
    function = Evaluator(sampler, context).function
    name = next(n for n, _ in function.globals if n.endswith("node_states"))
    rows = context.get_global(name).torch().shape[1]
    pointer_nodes = {
        tuple(path[:depth])
        for path, kinds in zip(DATA[case]["flavor_steps"], DATA[case]["step_kinds"])
        for depth, kind in enumerate(kinds)
        if kind == 3
    }
    # one row per distinct state plus the zero row, not one per pointer node
    assert 1 < rows < len(pointer_nodes) // 2


# --- in an Integrand --------------------------------------------------------

CM_ENERGY = 13000.0
# g g > g g, g g > u u~ (two orders), u u~ > g g, u g > u g (two orders),
# d d~ > g g, u u~ > d d~ and u u~ > s s~ (one class, ranked)
PIDS = [
    [21, 21, 21, 21],
    [21, 21, 2, -2],
    [21, 21, -2, 2],
    [2, -2, 21, 21],
    [2, 21, 2, 21],
    [2, 21, 21, 2],
    [1, -1, 21, 21],
    [2, -2, 1, -1],
    [2, -2, 3, -3],
]
I, L, C, P, R, PAD = range(6)
STEPS = dict(
    flavor_steps=[
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0],
        [1, 1, 2, 0, 0, 0],
        [2, 1, 3, 0, 0, 0],
        [2, 1, 3, 1, 0, 0],
        [3, 1, 2, 0, 0, 0],
        [1, 2, 4, 0, 1, 0],
        [1, 2, 4, 0, 1, 1],
    ],
    step_kinds=[
        [I, L, C, PAD, PAD, PAD],
        [I, L, C, P, P, PAD],
        [I, L, C, P, P, PAD],
        [I, L, C, PAD, PAD, PAD],
        [I, L, C, P, PAD, PAD],
        [I, L, C, P, PAD, PAD],
        [I, L, C, PAD, PAD, PAD],
        [I, L, C, P, P, R],
        [I, L, C, P, P, R],
    ],
    step_types=[
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 5, 6, 0],
        [0, 0, 0, 5, 6, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 5, 6, 0],
        [0, 0, 0, 5, 6, 0],
    ],
    step_anchors=[
        [-1] * 6,
        [-1, -1, -1, -1, 2, -1],
        [-1, -1, -1, -1, 3, -1],
        [-1] * 6,
        [-1, -1, -1, 0, -1, -1],
        [-1, -1, -1, 0, -1, -1],
        [-1] * 6,
        [-1, -1, -1, -1, 2, -1],
        [-1, -1, -1, -1, 2, -1],
    ],
    flavor_weights=[1.0] * 9,
    initial_types=[[3, 3], [2, 1], [2, 3], [2, 1]],
    token_count=5,
    ring_order=[0, 1, 2, 3],
    incoming_count=2,
    leg_count=4,
)


def write_pdf_grid(path):
    """An lhagrid1 file with a constant x f(x, Q) that differs per parton."""
    xs = np.geomspace(1e-7, 1.0, 30)
    qs = np.geomspace(1.0, 1e5, 20)
    pids = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 21]
    values = [0.1 + 0.05 * k for k in range(len(pids))]
    with open(path, "w") as f:
        f.write("PdfType: central\nFormat: lhagrid1\n---\n")
        f.write(" ".join(f"{x:.12e}" for x in xs) + "\n")
        f.write(" ".join(f"{q:.12e}" for q in qs) + "\n")
        f.write(" ".join(str(pid) for pid in pids) + "\n")
        row = " ".join(f"{v:.6e}" for v in values) + "\n"
        f.write(row * (len(xs) * len(qs)))
        f.write("---\n")


def build_integrand(context, tmp_path, madnis_training, **options):
    alphas_file = tmp_path / "alphas.info"
    alphas_file.write_text(
        "AlphaS_Qs: [1.0, 10.0, 100.0, 1000.0, 100000.0]\n"
        "AlphaS_Vals: [0.3, 0.2, 0.12, 0.1, 0.08]\n"
    )
    alphas_grid = ms.AlphaSGrid(str(alphas_file))
    alphas_grid.initialize_globals(context)
    pdf_file = tmp_path / "grid.dat"
    write_pdf_grid(pdf_file)
    pdf_grid = ms.PdfGrid(str(pdf_file))
    pdf_grid.initialize_globals(context)
    obs = ms.Observable([21] * 4, ms.Observable.obs_pt, [[21]])
    mapping = ms.PhaseSpaceMapping(
        [0.0] * 4, CM_ENERGY, cuts=ms.Cuts([ms.CutItem(obs, min=20.0)])
    )
    matrix_element = ms.MatrixElement(
        0xBADCAFE,
        4,
        ms.Integrand.matrix_element_inputs,
        ms.Integrand.matrix_element_outputs,
        1,
        True,
    )
    diff_xs = ms.DifferentialCrossSection(
        matrix_element=matrix_element,
        cm_energy=CM_ENERGY,
        running_coupling=None,
        energy_scale=ms.CachedScale(),
        pdf1=ms.CachedPdf(),
        pdf2=ms.CachedPdf(),
    )
    flow = ms.Flow(input_dim=mapping.random_dim(), prefix="test.flow")
    flow.initialize_globals(context, 1)
    cwnet = ms.ChannelWeightNetwork(
        channel_count=1, particle_count=4, prefix="test.cwnet"
    )
    cwnet.initialize_globals(context, 1)
    sampler = ms.DiscreteFlavorSequence(**STEPS, prefix="test.flavor", **options)
    sampler.initialize_globals(context, 1)
    integrand = ms.Integrand(
        mapping,
        [diff_xs],
        adaptive_map=flow,
        discrete_flavor=sampler,
        pid_options=PIDS,
        pdf_grid=pdf_grid,
        running_coupling=ms.RunningCoupling(alphas_grid),
        energy_scale=ms.EnergyScale(4, 91.188),
        chan_weight_net=cwnet,
        madnis_training=madnis_training,
        channel_indices=[0],
    )
    return integrand, sampler


@pytest.mark.parametrize("temper", [0.0, 0.3])
def test_integrand_stores_the_inputs_of_the_inverse(tmp_path, temper):
    context = new_context()
    integrand, sampler = build_integrand(context, tmp_path, True, train_temper=temper)
    function = integrand.function()
    names = list(function.outputs.keys())
    assert "pdf_prior" not in names
    for name in [
        "discrete_flavor_index",
        "flavor_momenta",
        "flavor_x",
        "flavor_initial_prior",
    ]:
        assert name in names
    prob_function = ms.IntegrandProbability(integrand).function()
    randomize(context, prob_function, 0.3, 20)
    outputs = dict(
        zip(
            names,
            (
                torch.from_dlpack(t)
                for t in ms.FunctionRuntime(function, context).call(
                    [torch.tensor([2000], dtype=torch.int64)]
                )
            ),
        )
    )
    args = [
        outputs[name]
        for name in [
            "latent",
            "channel_index_in_group",
            "discrete_flavor_index",
            "flavor_momenta",
            "flavor_x",
            "flavor_initial_prior",
        ]
    ]
    (density,) = (
        torch.from_dlpack(t)
        for t in ms.FunctionRuntime(prob_function, context).call(args)
    )
    passed = outputs["weight"] != 0
    assert int(passed.sum()) > 0
    assert torch.isfinite(density).all()
    adaptive_prob = outputs["adaptive_prob"][passed]
    flavors = outputs["discrete_flavor_index"][passed].long()
    if temper == 0.0:
        torch.testing.assert_close(adaptive_prob, density[passed], rtol=1e-10, atol=0.0)
    else:
        # drawn from the tempered mixture: adaptive_prob is its density,
        # (1 - tau) q + tau pi_cls times the flow density
        stored = [
            outputs[name][passed].contiguous()
            for name in ["flavor_momenta", "flavor_x", "flavor_initial_prior"]
        ]
        _, _, q = Evaluator(sampler, context)(
            torch.full((len(flavors),), 0.5, dtype=torch.float64),
            *stored,
            flavors.to(torch.int32),
        )
        pi_cls, _ = class_prior(STEPS, stored[2])
        pi_cls = pi_cls[torch.arange(len(flavors)), flavors]
        expected = density[passed] * (1 - temper + temper * pi_cls / q)
        torch.testing.assert_close(adaptive_prob, expected, rtol=1e-10, atol=0.0)
        assert not torch.allclose(adaptive_prob, density[passed])
    assert len(torch.unique(flavors)) == len(PIDS)


def test_integrand_generation_mode(tmp_path):
    context = new_context()
    integrand, _ = build_integrand(context, tmp_path, False)
    function = integrand.function()
    names = list(function.outputs.keys())
    outputs = dict(
        zip(
            names,
            (
                torch.from_dlpack(t)
                for t in ms.FunctionRuntime(function, context).call(
                    [torch.tensor([4000], dtype=torch.int64)]
                )
            ),
        )
    )
    weight = outputs["weight"]
    assert torch.isfinite(weight).all() and (weight > 0).any()
    flavors = outputs["flavor_index"][weight != 0].long()
    assert len(torch.unique(flavors)) == len(PIDS)
