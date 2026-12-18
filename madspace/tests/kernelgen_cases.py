"""Inputs and runners for the kernelgen tests and benchmarks.

kernelgen lives in the source tree, next to this directory. It is appended to
sys.path, after the installed madspace, which the source package would shadow.
"""

import sys
from pathlib import Path

import numpy as np

_SRC = str(Path(__file__).resolve().parent.parent)
if _SRC not in sys.path:
    sys.path.append(_SRC)

from kernelgen import autodiff, backend_numpy, dsl, kernels  # noqa: E402,F401
from kernelgen.dsl import REGISTRY  # noqa: E402
from kernelgen.ir import FLOATS  # noqa: E402

KERNELS = sorted(REGISTRY)


def run_np(name, args):
    return backend_numpy.run(REGISTRY[name].trace(), args)


def _beams(rng, n):
    e = rng.uniform(50.0, 3000.0, n)
    x1, x2 = rng.uniform(0.05, 1.0, n), rng.uniform(0.05, 1.0, n)
    z = np.zeros(n)
    pa = np.stack([x1 * e, z, z, x1 * e], 1)
    pb = np.stack([x2 * e, z, z, -x2 * e], 1)
    return pa, pb


def _masses(rng, n, m_max, massless):
    """Two masses below m_max / 2, a fraction `massless` of them exactly zero."""
    m1 = rng.uniform(0.01, 0.45, n) * m_max
    m2 = rng.uniform(0.01, 0.45, n) * m_max
    m1[rng.random(n) < massless] = 0.0
    m2[rng.random(n) < massless] = 0.0
    return m1, m2


def _single(value):
    return np.array(value, dtype=np.float64)


# extra dimensions of the ellipsis arguments in the tests
EXTRA = (3,)


def batched_shape(t, n, extra=EXTRA):
    """Array shape of a batched argument type."""
    return (n,) + (tuple(extra) if t.ellipsis else ()) + t.shape


MATH = {"add", "sub", "div", "sqrt", "square", "log", "pow", "min", "max", "abs"}


def _ellipsis_inputs(name, n, rng, massless, extra):
    """Math and observable inputs with the extra dimensions."""
    shape = (n,) + tuple(extra)
    if name == "add_int":
        ints = rng.integers(-1000, 1000, (2,) + shape, dtype=np.int32)
        return dict(in1=ints[0], in2=ints[1])
    if name in MATH:
        # some non-positive values for the clamps of sqrt, log and pow
        x = rng.uniform(-0.5, 3.0, shape)
        y = rng.uniform(0.5, 2.0, shape) * rng.choice([-1.0, 1.0], shape)
        if name == "pow":
            return dict(in1=x, in2=rng.uniform(-2.0, 2.0, shape))
        if name == "abs":
            return dict(input=x - 1.0)
        if name in ("add", "sub", "div", "min", "max"):
            return dict(in1=x, in2=y if name == "div" else x[::-1].copy())
        return dict(in1=x)

    def momentum():
        p3 = rng.normal(size=shape + (3,)) * 100.0
        m = rng.uniform(0.0, 50.0, shape)
        m[rng.random(shape) < massless] = 0.0
        e = np.sqrt(m**2 + (p3**2).sum(-1))
        return np.concatenate([e[..., None], p3], -1)

    if name.startswith("obs_delta_") or name == "obs_pair_mass":
        return dict(p1=momentum(), p2=momentum())
    return dict(p=momentum())


# kernels with dimensions of run-time size, and their sizes in the tests
LOOPS = {
    "rqs_find_bin", "rqs_forward", "rqs_inverse", "softmax", "softmax_prior",
    "reduce_sum", "reduce_sum_vector", "reduce_product",
    "madnis_multi_channel_variance",
}  # fmt: skip
N_BINS, N_DIM = 5, 6


def _spline(rng, shape, inverse):
    """Spline parameters as the flows produce them: bin sizes from a softmax,
    an input in [0, 1] with some outside, and the condition of its bin."""

    def sizes():
        z = rng.normal(size=shape + (N_BINS,))
        return np.exp(z) / np.exp(z).sum(-1, keepdims=True)

    in_sizes, out_sizes = sizes(), sizes()
    derivatives = rng.normal(size=shape + (N_BINS + 1,)) * 3.0
    x = rng.uniform(-0.1, 1.1, shape)
    if inverse:
        in_sizes, out_sizes = out_sizes, in_sizes
    find = dict(
        input=x, in_sizes=in_sizes, out_sizes=out_sizes, derivatives=derivatives
    )
    return find, run_np("rqs_find_bin", find)["condition"]


def _loop_inputs(name, n, rng, extra):
    shape = (n,) + tuple(extra)
    if name == "rqs_find_bin":
        return _spline(rng, shape, False)[0]
    if name in ("rqs_forward", "rqs_inverse"):
        find, condition = _spline(rng, shape, name == "rqs_inverse")
        return dict(input=find["input"], condition=condition)
    if name == "softmax":
        return dict(input=rng.normal(size=shape + (N_DIM,)) * 3.0)
    if name == "softmax_prior":
        return dict(
            input=rng.normal(size=(n, N_DIM)), prior=rng.uniform(0.1, 1.0, (n, N_DIM))
        )
    if name == "reduce_sum":
        return dict(in1=rng.normal(size=shape + (N_DIM,)))
    if name == "reduce_sum_vector":
        return dict(in1=rng.normal(size=shape + (N_DIM, 4)))
    if name == "reduce_product":
        x = rng.uniform(0.5, 2.0, (n, N_DIM)) * rng.choice([-1.0, 1.0], (n, N_DIM))
        # exact zeros: one in a tenth of the events, two in another tenth
        x[: n // 10, 2] = 0.0
        x[n // 10 : n // 5, 1:3] = 0.0
        return dict(in1=x)
    if name == "madnis_multi_channel_variance":
        return dict(
            vars=rng.uniform(0.1, 2.0, (n, N_DIM)),
            abs_means=rng.uniform(0.5, 2.0, (n, N_DIM)),
        )
    raise KeyError(name)


def base_name(name):
    """The instruction of a kernel without its precision suffix."""
    for suffix in ("_float32", "_float64"):
        if name.endswith(suffix) and len(REGISTRY[name].versions) > 1:
            return name[: -len(suffix)]
    return name


ACTIVATIONS = {
    "relu",
    "leaky_relu",
    "elu",
    "gelu",
    "sigmoid",
    "softplus",
    "scaled_tanh",
}
RQS32 = {"rqs_forward_with_float32", "rqs_inverse_with_float32"}


def make_inputs(name, n, seed=1, massless=0.2, extra=EXTRA):
    """Physical inputs for one kernel: batched arrays (n, ...) and singles without
    batch dimension. `massless` is the fraction of exactly massless particles,
    `extra` the extra dimensions of ellipsis arguments. Float32 arguments are
    rounded to single precision."""
    args = _make_inputs(name, n, seed, massless, extra)
    types = dict(REGISTRY[name].inputs)
    return {
        k: v.astype(np.float32) if types[k].dtype == "s" else v for k, v in args.items()
    }  # size arguments are Python ints


# kernels over the momenta of whole events, of N_PART particles
EVENTS = {
    "obs_sqrt_s", "scale_transverse_energy", "scale_transverse_mass",
    "scale_half_transverse_mass", "scale_partonic_energy", "cut_one", "cut_all",
    "cut_any", "cut_unphysical", "boost_beam", "boost_beam_inverse",
    "boost_to_zero_rapidity", "mirror_momenta", "momenta_to_x1x2", "pt_eta_phi_x",
    "invariants_from_momenta", "density_channel_weights", "boost_to_frame",
}  # fmt: skip
N_PART = 6


def _event(rng, n, massless):
    """Momenta (n, N_PART, 4): two massless beams along z and N_PART - 2
    outgoing particles that they balance, with their masses (-1 for massless
    ones, whose mass is then read off the momentum)."""
    k = N_PART - 2
    p3 = rng.normal(size=(n, k, 3)) * rng.uniform(10.0, 200.0, (n, 1, 1))
    mass = rng.uniform(0.0, 50.0, (n, k))
    mass[rng.random((n, k)) < massless] = 0.0
    e = np.sqrt(mass**2 + (p3**2).sum(-1))
    out = np.concatenate([e[..., None], p3], -1)
    tot = out.sum(1)
    # beams along z: transverse momentum removed from the last particle
    out[:, -1, 1:3] -= tot[:, 1:3]
    out[:, -1, 0] = np.sqrt(mass[:, -1] ** 2 + (out[:, -1, 1:] ** 2).sum(-1))
    tot = out.sum(1)
    e_a, e_b = (tot[:, 0] + tot[:, 3]) / 2, (tot[:, 0] - tot[:, 3]) / 2
    z = np.zeros(n)
    pa = np.stack([e_a, z, z, e_a], 1)
    pb = np.stack([e_b, z, z, -e_b], 1)
    masses = np.concatenate([[0.0, 0.0], np.where(rng.random(k) < 0.5, 25.0, -1.0)])
    return np.concatenate([pa[:, None], pb[:, None], out], 1), masses


def _event_inputs(name, n, rng, massless):
    p, masses = _event(rng, n, massless)
    if name == "boost_to_frame":
        # the rest frame of a light particle is a large boost, which amplifies
        # rounding: the particle that defines the frame has a mass of 10 to 50
        k = 3
        mass = rng.uniform(10.0, 50.0, n)
        p[:, k, 0] = np.sqrt(mass**2 + (p[:, k, 1:] ** 2).sum(1))
    x1, x2 = rng.uniform(0.01, 1.0, n), rng.uniform(0.01, 1.0, n)
    obs = rng.uniform(0.0, 10.0, n)
    if name == "boost_beam" or name == "boost_beam_inverse":
        # masses from the momenta of particles of mass 25, -1 for the others
        m2 = p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
        masses = np.where(masses > 0, np.sqrt(np.maximum(m2[0], 0.0)), masses)
        return dict(p1=p, masses=masses, x1=x1, x2=x2)
    if name == "cut_one":
        return dict(obs=obs, min=np.array(2.0), max=np.array(8.0))
    if name in ("cut_all", "cut_any"):
        return dict(obs=rng.uniform(0.0, 10.0, (n, 5)) ** 0.3 * 3.0,
                    min=np.array(2.0), max=np.array(4.5))  # fmt: skip
    if name == "cut_unphysical":
        w = rng.normal(size=n)
        w[rng.random(n) < 0.05] = np.nan
        p[rng.random((n, N_PART, 4)) < 0.01] = np.nan
        x1[rng.random(n) < 0.05] = np.nan
        x2[rng.random(n) < 0.05] = 1.5
        return dict(w_in=w, p=p, x1=x1, x2=x2)
    if name == "mirror_momenta":
        return dict(p_ext=p, mirror=rng.integers(0, 2, n, dtype=np.int32))
    if name == "momenta_to_x1x2":
        return dict(p_ext=p, e_cm=np.array(13000.0))
    if name == "pt_eta_phi_x":
        return dict(p_ext=p, x1=x1, x2=x2)
    if name == "boost_to_frame":
        # a single particle defines the frame, which leaves it at rest
        return dict(p_ext=p, frame_mask=_ints([0, 0, 0, 1, 0, 0]))
    if name == "boost_to_zero_rapidity":
        mask = np.array([0, 0, 1, 1, 0, 1], dtype=np.int32)
        return dict(p_ext=p, frame_mask=mask)
    if name == "invariants_from_momenta":
        factors = rng.integers(-1, 2, (3, N_PART)).astype(np.float64)
        return dict(p_ext=p, factors=factors)
    if name == "density_channel_weights":
        d = rng.exponential(size=(n, N_PART))
        bad = rng.random((n, N_PART))
        d[bad < 0.1] = -1.0
        d[(bad > 0.1) & (bad < 0.15)] = np.inf
        d[(bad > 0.15) & (bad < 0.2)] = np.nan
        d[: n // 20] = -1.0  # every inverse failed: uniform weights
        mask = (rng.random((n, N_PART)) < 0.8).astype(np.float64)
        return dict(densities=d, mask=mask)
    momenta = p
    if name == "obs_sqrt_s":
        return dict(p_ext=momenta)
    return dict(momenta=momenta)


RAMBO = {
    "fast_rambo_massless", "fast_rambo_massless_inverse", "fast_rambo_massless_com",
    "fast_rambo_massive", "fast_rambo_massive_inverse", "fast_rambo_massive_com",
}  # fmt: skip
CHILI = {"chili_forward", "chili_inverse"}


def _rambo_inputs(name, n, rng, massless):
    k = N_PART
    r = rng.uniform(1e-6, 1.0 - 1e-6, (n, 3 * k - 4))
    e_cm = rng.uniform(100.0, 3000.0, n)
    masses = rng.uniform(0.0, 1.0, (n, k)) * e_cm[:, None] / (2 * k)
    masses[rng.random((n, k)) < massless] = 0.0
    p3 = rng.normal(size=(n, 3)) * e_cm[:, None] * 0.5
    p0 = np.concatenate([np.sqrt(e_cm**2 + (p3**2).sum(1))[:, None], p3], 1)
    base = name.removesuffix("_inverse")
    args = dict(r=r, e_cm=e_cm)
    if "massive" in base:
        args["masses"] = masses
    if not name.endswith("_inverse"):
        if not base.endswith("_com"):
            args["p0"] = p0
        return args
    args["p0"] = p0
    p_out = run_np(base, args)["p_out"]
    out = dict(p_out=p_out, e_cm=e_cm)
    if "massive" in base:
        out["masses"] = masses
    return out


def _chili_inputs(name, n, rng, massless):
    k = N_PART - 2
    e_cm = rng.uniform(500.0, 13000.0, n)
    m_out = rng.uniform(0.0, 100.0, (n, k))
    m_out[rng.random((n, k)) < massless] = 0.0
    pt_min = np.array([20.0, 0.0, 10.0, 0.0])[:k]
    y_max = np.array([5.0, 1e3, 2.5, 4.0])[:k]
    args = dict(r=rng.uniform(1e-6, 1.0 - 1e-6, (n, 3 * k - 2)), e_cm=e_cm,
                m_out=m_out, pt_min=pt_min, y_max=y_max)  # fmt: skip
    # without the points where the last particle's rapidity range is empty
    # (NaN momenta, in C++ alike), so that gradients can be compared
    p_ext = run_np("chili_forward", args)["p_ext"]
    ok = np.isfinite(p_ext).all((1, 2))
    p_ext = p_ext[ok]
    args = {
        key: v[ok] if key in ("r", "e_cm", "m_out") else v for key, v in args.items()
    }
    if len(p_ext) < n:
        more = _chili_inputs(name, n - len(p_ext), rng, massless)
        if name == "chili_forward":
            return {key: v if key in ("pt_min", "y_max") else np.concatenate([v, more[key]])
                    for key, v in args.items()}  # fmt: skip
        p_ext = np.concatenate([p_ext, more["p_ext"]])
        for key in ("e_cm", "m_out"):
            args[key] = np.concatenate([args[key], more[key]])
    if name == "chili_forward":
        return args
    return dict(p_ext=p_ext, e_cm=e_cm, m_out=m_out, pt_min=pt_min, y_max=y_max)


INDEXED = {
    "one_hot", "gather", "gather_int", "gather_vector", "select_int", "select",
    "select_with_float32", "select_vector", "permute_momenta", "sample_discrete",
    "sample_discrete_inverse", "sample_discrete_probs", "sample_discrete_probs_reuse",
    "sample_discrete_probs_inverse", "vegas_forward", "vegas_inverse",
    "collect_channel_weights", "sde2_channel_weights", "subchannel_weights",
    "apply_subchannel_weights", "compress_channel_weights", "restore_channel_weights",
}  # fmt: skip


def _ints(values):
    return np.asarray(values, dtype=np.int32)


def _probs(rng, n, k):
    """Probabilities with zeros, and rows that are all zero."""
    probs = rng.uniform(0.0, 1.0, (n, k))
    probs[rng.random((n, k)) < 0.2] = 0.0
    probs[: n // 20] = 0.0
    return probs


def _indexed_inputs(name, n, rng):
    """Kernels with integer indices into their arguments, k options."""
    k = 7
    index = _ints(rng.integers(0, k, n))
    if name == "one_hot":
        return dict(index=_ints(rng.integers(-1, k + 1, n)), option_count=k)
    if name == "gather":
        return dict(index=index, choices=rng.normal(size=(n, k)))
    if name == "gather_int":
        return dict(index=index, choices=_ints(rng.integers(-5, 50, k)))
    if name == "gather_vector":
        return dict(index=index, choices=rng.normal(size=(n, k, 3)))
    if name == "select_int":
        return dict(input=_ints(rng.integers(-5, 50, (n, k))),
                    indices=_ints(rng.integers(0, k, (n, 4))))  # fmt: skip
    if name in ("select", "select_with_float32"):
        return dict(input=rng.normal(size=(n, k)), indices=_ints([3, 0, 3, 6]))
    if name == "select_vector":
        return dict(input=rng.normal(size=(n, k, 3)),
                    indices=_ints(rng.integers(0, k, (n, 4))))  # fmt: skip
    if name == "permute_momenta":
        perms = _ints([rng.permutation(6) for _ in range(3)])
        return dict(momenta=rng.normal(size=(n, 6, 4)), permutations=perms,
                    index=_ints(rng.integers(0, 3, n)))  # fmt: skip
    if name == "sample_discrete":
        return dict(r=rng.random(n), option_count=_ints(rng.integers(1, 10, n)))
    if name == "sample_discrete_inverse":
        return dict(index=index, option_count=_ints(k))
    if name == "sample_discrete_probs":
        return dict(r=rng.random(n), probs=_probs(rng, n, k))
    if name == "sample_discrete_probs_reuse":
        return dict(r=rng.random(n), probs=_probs(rng, n, k),
                    preferred=_ints(rng.integers(-1, k, n)))  # fmt: skip
    if name == "sample_discrete_probs_inverse":
        return dict(index=index, probs=_probs(rng, n, k))
    if name in ("vegas_forward", "vegas_inverse"):
        dims, bins = 3, 8
        widths = rng.uniform(0.1, 1.0, (dims, bins))
        grid = np.concatenate([np.zeros((dims, 1)), np.cumsum(widths, 1)], 1)
        grid /= grid[:, -1:]
        grid[:, -1] = 1.0
        return dict(input=rng.uniform(0.0, 1.0 - 1e-12, (n, dims)), grid=grid)
    if name == "collect_channel_weights":
        amp2 = rng.exponential(size=(n, k))
        amp2[: n // 20] = 0.0
        # -1 and 5 are not channels
        return dict(amp2=amp2, channel_indices=_ints([0, 1, 1, 2, -1, 3, 5]),
                    channel_count=4)  # fmt: skip
    if name in ("sde2_channel_weights", "subchannel_weights"):
        c = 5
        args = dict(
            invariants=rng.uniform(10.0, 1e4, (n, 6)),
            masses=rng.uniform(0.0, 100.0, (c, 2)),
            widths=rng.uniform(0.5, 5.0, (c, 2)),
            indices=_ints(rng.integers(-1, 6, (c, 2))),
        )
        if name == "subchannel_weights":
            args.update(on_shell=_ints(rng.integers(0, 2, (c, 2))),
                        group_sizes=_ints([2, 3]))  # fmt: skip
        return args
    if name == "apply_subchannel_weights":
        return dict(
            channel_weights_in=rng.uniform(size=(n, 3)),
            subchannel_weights=rng.uniform(size=(n, 4)),
            channel_indices=_ints([0, 2, 1, 2, 0]),
            subchannel_indices=_ints([-1, 0, 3, -1, 2]),
        )
    compress = dict(channel_index=index, channel_weights=rng.uniform(size=(n, k)),
                    keep_count=3)  # fmt: skip
    if name == "compress_channel_weights":
        return compress
    out = run_np("compress_channel_weights", compress)
    return dict(chan_weight_values=out["chan_weight_values"],
                chan_weight_indices=_ints(out["chan_weight_indices"]), full_count=k)  # fmt: skip


def _padded_knots(knots):
    """Knots padded by -inf and +inf, as the PDF and alpha_s grids."""
    return np.concatenate([[-np.inf], knots, [np.inf]])


def _pdf_inputs(name, n, rng):
    """Points within the grid, below and above it in x and Q, at knots, and x or
    Q that is not positive."""
    q = np.exp(rng.uniform(np.log(0.5), np.log(2e4), n))
    q[::7] = rng.choice([0.0, -1.0, 1.0, 10.0, 1e5], len(q[::7]))
    logq2 = np.linspace(np.log(1.0), np.log(1e8), 12)
    if name == "interpolate_alpha_s":
        knots = _padded_knots(logq2)
        coeffs = rng.uniform(0.05, 0.3, (4, len(knots) - 1))
        q[1::11] = np.sqrt(np.exp(logq2[rng.integers(0, len(logq2), len(q[1::11]))]))
        return dict(q=q, grid_logq2=knots, grid_coeffs=coeffs)
    logx = np.linspace(np.log(1e-7), 0.0, 20)
    x = np.exp(rng.uniform(np.log(1e-9), np.log(1.2), n))
    x[3::13] = rng.choice([0.0, -0.1, 1e-7, 1.0], len(x[3::13]))
    pids = 5
    nodes = (len(logx) + 1) * (len(logq2) + 1)
    # positive and negative densities, both branches of the extrapolations
    coeffs = rng.uniform(-0.2, 1.0, (16, pids, nodes))
    return dict(
        x=x, q=q, pid_indices=_ints(rng.integers(0, pids, (n, 3))),
        grid_logx=_padded_knots(logx), grid_logq2=_padded_knots(logq2),
        grid_coeffs=coeffs,
    )  # fmt: skip


def _make_inputs(name, n, seed, massless, extra):
    rng = np.random.default_rng(seed)
    base = base_name(name)
    shape = (n,) + tuple(extra)
    if name in ("interpolate_pdf", "interpolate_alpha_s"):
        return _pdf_inputs(name, n, rng)
    if name in INDEXED:
        return _indexed_inputs(name, n, rng)
    if name in EVENTS:
        return _event_inputs(name, n, rng, massless)
    if name in RAMBO:
        return _rambo_inputs(name, n, rng, massless)
    if name in CHILI:
        return _chili_inputs(name, n, rng, massless)
    if base in ACTIVATIONS:
        # both sides of the kinks, and beyond the softplus threshold of 20; gelu
        # closer to 0, where 1 + erf does not cancel to rounding noise
        return dict(in1=rng.normal(size=shape) * (2.0 if base == "gelu" else 8.0))
    if base == "mul":
        return dict(in1=rng.normal(size=shape), in2=rng.normal(size=shape))
    if base in ("convert_float32", "convert_float64"):
        return dict(in1=rng.normal(size=shape) * 10.0 ** rng.uniform(-5, 5, shape))
    if base in RQS32:
        find, condition = _spline(rng, shape, base == "rqs_inverse_with_float32")
        return dict(input=find["input"], condition=condition)
    if name in LOOPS:
        return _loop_inputs(name, n, rng, extra)
    if REGISTRY[name].trace().ellipsis:
        return _ellipsis_inputs(name, n, rng, massless, extra)
    r = rng.random(n)
    if name.startswith("madnis_"):
        f, q = rng.normal(size=n), rng.uniform(0.1, 2.0, n)
        return {
            "madnis_abs_weight": dict(f=f, q=q),
            "madnis_softclip": dict(
                f=f * 10,
                q=q,
                norm=rng.uniform(0.5, 2, n),
                threshold=rng.uniform(1, 5, n),
            ),
            "madnis_variance": dict(
                f=f, g=rng.uniform(0.1, 2, n), q=q, mean=rng.normal(size=n)
            ),
            "madnis_single_channel_variance": dict(
                var=rng.uniform(0.1, 2, n), abs_mean=rng.uniform(0.5, 2, n)
            ),
        }[name]

    inverse = name.endswith("_inverse")
    base = name.removesuffix("_inverse")
    if base in (
        "uniform_invariant", "breit_wigner_invariant", "stable_invariant",
        "stable_invariant_nu", "flat_window_breit_wigner_invariant",
    ):  # fmt: skip
        args = {"r": r}
        if "breit_wigner" in base:
            args.update(mass=_single(91.19), width=_single(2.5))
            if "flat_window" in base:
                args["window"] = _single(5.0)
            s_min = rng.uniform(0.0, 9000.0, n)
            args.update(s_min=s_min, s_max=s_min + rng.uniform(10.0, 1e4, n))
        else:
            if "stable" in base:
                args["mass"] = _single(0.0)
                if base.endswith("_nu"):
                    args["nu"] = _single(0.8)
            s_min = rng.uniform(1.0, 100.0, n)
            args.update(s_min=s_min, s_max=s_min + rng.uniform(1.0, 1e4, n))
        if inverse:
            args["s"] = run_np(base, args)["s"]
            del args["r"]
            args = {"s": args.pop("s"), **args}
        return args

    if base in ("two_body_decay_com", "two_body_decay"):
        m0 = rng.uniform(50.0, 500.0, n)
        m1, m2 = _masses(rng, n, m0, massless)
        args = dict(r_phi=r, r_cos_theta=rng.random(n), m0=m0, m1=m1, m2=m2)
        if base == "two_body_decay":
            p3 = rng.normal(size=(n, 3)) * 300.0
            args["p0"] = np.concatenate(
                [np.sqrt(m0**2 + (p3**2).sum(1))[:, None], p3], 1
            )
        if inverse:
            out = run_np(base, args)
            return dict(p1=out["p1"], p2=out["p2"])
        return args

    if base in (
        "two_to_two_particle_scattering_com", "two_to_two_particle_scattering",
        "double_t_scattering",
    ):  # fmt: skip
        pa, pb = _beams(rng, n)
        if base == "two_to_two_particle_scattering_com":
            # the com frame of a pair of beams
            p_tot = pa + pb
            beta = p_tot[:, 3] / p_tot[:, 0]
            gamma = 1.0 / np.sqrt(1.0 - beta**2)
            for p in (pa, pb):
                e, pz = p[:, 0].copy(), p[:, 3].copy()
                p[:, 0], p[:, 3] = gamma * (e - beta * pz), gamma * (pz - beta * e)
        e_cm = np.sqrt((pa[:, 0] + pb[:, 0]) ** 2 - (pa[:, 3] + pb[:, 3]) ** 2)
        m1, m2 = _masses(rng, n, e_cm, massless)
        t = run_np("t_inv_min_max", dict(pa=pa, pb=pb, m1=m1, m2=m2))
        t_abs = t["t_min"] + rng.random(n) * (t["t_max"] - t["t_min"])
        args = dict(r_phi=r, pa=pa, pb=pb, t_abs=t_abs, m1=m1, m2=m2)
        if base == "double_t_scattering":
            out = run_np("two_to_two_particle_scattering", args)
            p1 = out["p1"]

            def t_of(p):
                d = p - p1
                return -(d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1))

            args = dict(r_phi=r, pa=pa, pb=pb, t1_abs=t_of(pa), t2_abs=t_of(pb), m1=m1)
        if inverse:
            out = run_np(base, args)
            return dict(p1=out["p1"], p2=out["p2"], pa=pa, pb=pb)
        return args

    if base == "com_cos_theta_window":
        m0 = rng.uniform(50.0, 500.0, n)
        m1, m2 = _masses(rng, n, m0, massless)
        args = dict(
            r_cos_theta=r, m0=m0, m1=m1, m2=m2, x1=rng.uniform(0.01, 1, n),
            x2=rng.uniform(0.01, 1, n), pt_min=_single(10.0), y_max1=_single(2.5),
            y_max2=_single(-1.0),
        )  # fmt: skip
        if inverse:
            r_out = run_np(base, args)["r_out"]
            del args["r_cos_theta"]
            args = {"r_out": r_out, **args}
        return args

    if name in ("r_to_x1x2_window", "x1x2_to_r_window"):
        s_lab, y_max = _single(13000.0**2), _single(1.5)
        args = dict(r=r, s_hat=rng.uniform(100.0, 1e6, n), s_lab=s_lab, y_max=y_max)
        if name == "x1x2_to_r_window":
            out = run_np("r_to_x1x2_window", args)
            return dict(x1=out["x1"], x2=out["x2"], s_lab=s_lab, y_max=y_max)
        return args
    if base == "lepton_x_sample":
        x_min = rng.uniform(0.0, 0.99, n)
        width = 1.0 - x_min
        width[rng.random(n) < 0.05] = 0.0  # empty ranges
        args = dict(
            r=r, x_min=x_min, width=width, power=_single(0.8),
            jacobian_power=_single(0.8),
        )  # fmt: skip
        if inverse:
            out = run_np(base, args)
            return dict(
                one_minus_x=out["one_minus_x"], width=width, power=args["power"],
                jacobian_power=args["jacobian_power"],
            )  # fmt: skip
        return args
    if name == "diff_cross_section":
        return dict(
            x1=rng.uniform(1e-3, 1, n), x2=rng.uniform(1e-3, 1, n),
            pdf1=rng.uniform(0, 10, n), pdf2=rng.uniform(0, 10, n),
            matrix_element=rng.uniform(0, 1e-3, n), e_cm2=_single(13000.0**2),
        )  # fmt: skip
    if name.startswith(("three_body_decay", "s23_", "two_to_three")):
        return _three_particle_inputs(name, rng, n, massless)
    if (
        name.startswith(("t_inv_", "t_rapidity", "t1_", "t2_"))
        and name != "t_inv_min_max"
    ):
        return _t_channel_inputs(name, rng, n, r, massless)

    if name == "com_p_in":
        return dict(e_cm=rng.uniform(10.0, 1000.0, n))
    if name == "r_to_x1x2":
        return dict(r=r, s_hat=rng.uniform(100.0, 1e6, n), s_lab=_single(13000.0**2))
    if name == "x1x2_to_r":
        return dict(
            x1=rng.uniform(1e-3, 1, n),
            x2=rng.uniform(1e-3, 1, n),
            s_lab=_single(13000.0**2),
        )
    if name == "t_inv_min_max":
        pa, pb = _beams(rng, n)
        e_cm = np.sqrt((pa[:, 0] + pb[:, 0]) ** 2 - (pa[:, 3] + pb[:, 3]) ** 2)
        m1, m2 = _masses(rng, n, e_cm, massless)
        return dict(pa=pa, pb=pb, m1=m1, m2=m2)
    raise KeyError(name)


def _com_beams(rng, n):
    """Two massless beams in their centre-of-mass frame, with x1, x2."""
    e = rng.uniform(50.0, 3000.0, n)
    z = np.zeros(n)
    pa = np.stack([e, z, z, e], 1)
    pb = np.stack([e, z, z, -e], 1)
    return pa, pb, rng.uniform(0.01, 1.0, n), rng.uniform(0.01, 1.0, n)


def _three_masses(rng, n, m0, massless):
    """Three masses with a sum below m0, a fraction `massless` exactly zero."""
    ms = [rng.uniform(0.01, 0.3, n) * m0 for _ in range(3)]
    for m in ms:
        m[rng.random(n) < massless] = 0.0
    return ms


def _three_particle_inputs(name, rng, n, massless):
    """Three-body decays, and the s23 ranges and maps of 2 -> 3 scattering, from
    three particles produced by a pair of beams."""
    decay = dict(
        r_e1=rng.random(n), r_e2=rng.random(n), r_phi=rng.random(n),
        r_cos_theta=rng.random(n), r_beta=rng.random(n),
    )  # fmt: skip
    if name in ("three_body_decay_inverse", "three_body_decay_com_inverse") or (
        name == "two_to_three_particle_scattering_inverse"
    ):
        # the inverses rebuild masses from p^2, rounding noise of size
        # sqrt(eps) E for massless momenta, which their outputs inherit
        massless = 0.0
    if name.startswith("three_body_decay"):
        m0 = rng.uniform(50.0, 500.0, n)
        m1, m2, m3 = _three_masses(rng, n, m0, massless)
        args = dict(**decay, m0=m0, m1=m1, m2=m2, m3=m3)
        base = name.removesuffix("_inverse")
        if base == "three_body_decay":
            p3 = rng.normal(size=(n, 3)) * 300.0
            args["p0"] = np.concatenate(
                [np.sqrt(m0**2 + (p3**2).sum(1))[:, None], p3], 1
            )
        if name.endswith("_inverse"):
            out = run_np(base, args)
            return dict(p1=out["p1"], p2=out["p2"], p3=out["p3"])
        return args

    pa, pb, _, _ = _com_beams(rng, n)
    e_cm = 2.0 * pa[:, 0]
    m1, m2, m3 = _three_masses(rng, n, e_cm, massless)
    out = run_np("three_body_decay_com", dict(**decay, m0=e_cm, m1=m1, m2=m2, m3=m3))
    p1, p2, p3 = out["p1"], out["p2"], out["p3"]
    p12 = p1 + p2
    q = pa - p1
    t1_abs = -(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1))
    etmin_1, etmin_2 = (
        rng.uniform(0.0, 0.05, n) * e_cm,
        rng.uniform(0.0, 0.05, n) * e_cm,
    )
    etmin_1[rng.random(n) < 0.3] = 0.0
    etmin_2[rng.random(n) < 0.3] = 0.0
    cuts = dict(etmin_1=etmin_1, etmin_2=etmin_2, drcut=rng.uniform(0.2, 0.6, n))
    s_range = run_np(
        "s23_min_max", dict(pa=pa, p12=p12, p3=p3, t1_abs=t1_abs, m1=m1, m2=m2)
    )
    lo, hi = s_range["s23_min"], s_range["s23_max"]
    s23_min_cut = lo + rng.uniform(-0.5, 0.5, n) * (hi - lo)
    s23_min_cut[rng.random(n) < 0.3] = 0.0
    cuts["s23_min_cut"] = s23_min_cut
    u = rng.random(n)
    phi_choice = rng.integers(0, 2, n, dtype=np.int32)
    scatter = dict(
        pa=pa, p12=p12, p3=p3, u=u, u_c=1.0 - u, t1_abs=t1_abs, m1=m1, m2=m2
    )  # fmt: skip
    if name == "two_to_three_particle_scattering":
        return dict(phi_choice=phi_choice, **scatter)
    if name == "two_to_three_particle_scattering_inverse":
        return dict(p1=p1, p2=p2, p3=p3, pa=pa, p12=p12, t1_abs=t1_abs)
    if name == "two_to_three_branch_choice":
        # with pa along z the two solutions are mirror images about a plane
        # containing z and pass the same cuts: tilt the event about x
        angle = rng.uniform(0.0, 0.8, n)
        c, s_ = np.cos(angle), np.sin(angle)

        def tilt(p):
            return np.stack(
                [p[:, 0], p[:, 1], c * p[:, 2] - s_ * p[:, 3],
                 s_ * p[:, 2] + c * p[:, 3]], 1,
            )  # fmt: skip

        for key in ("pa", "p12", "p3"):
            scatter[key] = tilt(scatter[key])
        return dict(
            phi_choice_in=phi_choice, **scatter, etmin_1=4 * etmin_1,
            etmin_2=4 * etmin_2,
        )  # fmt: skip
    if name == "s23_min_max":
        return dict(pa=pa, p12=p12, p3=p3, t1_abs=t1_abs, m1=m1, m2=m2)
    if name == "s23_value_and_min_max":
        return dict(pa=pa, p3=p3, t1_abs=t1_abs, p1=p1, p2=p2)
    if name == "s23_min_max_cut":
        return dict(pa=pa, p12=p12, p3=p3, t1_abs=t1_abs, m1=m1, m2=m2, **cuts)
    if name == "s23_value_and_min_max_cut":
        return dict(pa=pa, p3=p3, t1_abs=t1_abs, p1=p1, p2=p2, **cuts)
    # sampling range: a part of the physical range, the whole range for a third
    a = lo + rng.uniform(0.0, 0.4, n) * (hi - lo)
    b = hi - rng.uniform(0.0, 0.4, n) * (hi - lo)
    whole = rng.random(n) < 0.3
    a[whole], b[whole] = lo[whole], hi[whole]
    if name == "s23_position":
        return dict(s23=lo + rng.random(n) * (hi - lo), s_phys_min=lo, s_phys_max=hi)
    sample = dict(
        r=rng.random(n), s_min=a, s_max=b, s_phys_min=lo, s_phys_max=hi,
        power=_single(0.7), mass=_single(10.0),
    )  # fmt: skip
    if name == "s23_arcsine_sample":
        return sample
    if name == "s23_arcsine_sample_inverse":
        out = run_np("s23_arcsine_sample", sample)
        del sample["r"]
        return dict(u=out["u"], u_c=out["u_c"], **sample)
    raise KeyError(name)


def _t_channel_inputs(name, rng, n, r, massless):
    """t-channel bounds, values and clamps: beams, masses, ETmin floors (a fifth
    zero), a t inside its kinematic range and the momenta it gives."""
    pa, pb, x1, x2 = _com_beams(rng, n)
    e_cm = 2.0 * pa[:, 0]
    m1, m2 = _masses(rng, n, e_cm, massless)
    etmin_1, etmin_2 = rng.uniform(0.0, 0.1, n) * e_cm, rng.uniform(0.0, 0.1, n) * e_cm
    etmin_1[rng.random(n) < 0.2] = 0.0
    etmin_2[rng.random(n) < 0.2] = 0.0
    t = run_np("t_inv_min_max", dict(pa=pa, pb=pb, m1=m1, m2=m2))
    t_abs = t["t_min"] + r * (t["t_max"] - t["t_min"])
    out = run_np(
        "two_to_two_particle_scattering",
        dict(r_phi=rng.random(n), pa=pa, pb=pb, t_abs=t_abs, m1=m1, m2=m2),
    )
    p1, p2 = out["p1"], out["p2"]
    clamp = dict(
        x1=x1, x2=x2, beam_sign=_single(1.0), y_max1=_single(2.5),
        y_max2=_single(4.0),
    )  # fmt: skip
    if name == "t_inv_value_and_min_max":
        return dict(pa=pa, pb=pb, p1=p1, p2=p2)
    if name == "t_inv_value":
        return dict(pa=pa, pb=pb, p1=p1, p2=p2, m1=m1, m2=m2)
    if name == "t_inv_min_max_cut":
        return dict(pa=pa, pb=pb, m1=m1, m2=m2, etmin_1=etmin_1, etmin_2=etmin_2)
    if name == "t_inv_value_and_min_max_cut":
        return dict(pa=pa, pb=pb, p1=p1, p2=p2, etmin_1=etmin_1, etmin_2=etmin_2)
    if name == "t_rapidity_clamp":
        return dict(
            t_min=t["t_min"], t_max=t["t_max"], pa=pa, pb=pb, m1=m1, m2=m2, **clamp
        )
    # double-t central block: p1 of mass m1 against a recoil of at least mir_min
    mir_min = m2
    doublet = dict(pa=pa, pb=pb, m1=m1, mir_min=mir_min)
    et = dict(etmin_i=etmin_1, etmin_ir=etmin_2)
    t1 = run_np("t1_inv_min_max_doublet", dict(**doublet, **et))
    t1_abs = t1["t_min"] + r * (t1["t_max"] - t1["t_min"])
    if name == "t1_inv_min_max_doublet":
        return dict(**doublet, **et)
    if name == "t1_inv_value_and_min_max_doublet":
        return dict(pa=pa, pb=pb, p1=p1, m1=m1, mir_min=mir_min, **et)
    if name == "t2_inv_min_max_doublet":
        return dict(**doublet, t1_abs=t1_abs, **et)
    if name == "t2_inv_value_and_min_max_doublet":
        return dict(pa=pa, pb=pb, p1=p1, m1=m1, mir_min=mir_min, t1_abs=t1_abs, **et)
    if name == "t1_rapidity_clamp_doublet":
        return dict(
            t1_min=t1["t_min"], t1_max=t1["t_max"], **doublet, etmin_1=etmin_1,
            etmin_2=etmin_2, **clamp,
        )  # fmt: skip
    if name == "t2_rapidity_clamp_doublet":
        t2 = run_np("t2_inv_min_max_doublet", dict(**doublet, t1_abs=t1_abs, **et))
        return dict(
            t2_min=t2["t_min"], t2_max=t2["t_max"], pa=pa, pb=pb, m1=m1,
            t1_abs=t1_abs, **clamp,
        )  # fmt: skip
    raise KeyError(name)


def tensor_inputs(kdef):
    """The inputs passed as tensors: not the size arguments, which are counts
    given to the function builder."""
    return [(n, t) for n, t in kdef.inputs if t.dtype != "z"]


def madspace_function(name, args):
    """A madspace Function that runs the one instruction `name`, with the
    argument shapes of `args` (the output shapes from the numpy backend)."""
    import madspace as ms

    kdef = REGISTRY[name]
    types = dict(kdef.inputs)
    # output shapes from two events
    outs = run_np(
        name,
        {k: v if types[k].single else np.asarray(v)[:2] for k, v in args.items()},
    )

    def mtype(t, value):
        dtype = {
            "f": ms.DataType.float64, "s": ms.DataType.float32, "i": ms.DataType.int32
        }[t.dtype]  # fmt: skip
        shape = list(np.shape(value))
        if t.single:
            return ms.Type(dtype, ms.BatchSize.one, shape)
        return ms.Type(dtype, ms.batch_size, shape[1:])

    inputs = tensor_inputs(kdef)
    fb = ms.FunctionBuilder(
        ms.NamedTypes([(n, mtype(t, args[n])) for n, t in inputs]),
        ms.NamedTypes([(n, mtype(t, outs[n])) for n, t in kdef.outputs]),
    )
    positions = {n: i for i, (n, _) in enumerate(inputs)}
    values = [
        int(args[n]) if t.dtype == "z" else fb.input(positions[n])
        for n, t in kdef.inputs
    ]
    outs = getattr(fb, base_name(name))(*values)
    if len(kdef.outputs) == 1:
        outs = [outs]
    for i, out in enumerate(outs):
        fb.output(i, out)
    return fb.function()


def device_context(device):
    """A madspace context on a torch device: cpu (one thread) or cuda."""
    import madspace as ms

    if str(device).startswith("cuda"):
        return ms.Context(ms.cuda_device())
    return ms.Context(ms.cpu_device(), 1)


def to_numpy(tensor):
    import torch

    return torch.from_dlpack(tensor).cpu().numpy().copy()


def run_madspace_backward(
    name, args, output_grads, context=None, device="cpu", call_args=None
):
    """Input grads of the instruction `name` from the madspace backward pass,
    for the float inputs (float64 and float32) with a batch dimension.
    call_args: the inputs passed to the call, if not args (which give the types)."""
    import torch

    kdef = REGISTRY[name]
    if context is None:
        context = device_context(device)
    runtime = ms_runtime(name, args, context)
    args = args if call_args is None else call_args
    inputs = tensor_inputs(kdef)
    grad_inputs = [not t.single and t.dtype in FLOATS for _, t in inputs]
    _, local_grads, eval_grad = runtime.call_with_grad(
        [torch.tensor(args[n], device=device) for n, _ in inputs], grad_inputs
    )
    saved = [None if g is None else torch.from_dlpack(g) for g in local_grads]
    input_grads, _ = runtime.call_backward(
        # integer outputs get no gradient, as in the torch interface
        [
            (
                torch.tensor(
                    output_grads[n],
                    dtype=torch.float32 if t.dtype == "s" else torch.float64,
                    device=device,
                )
                if t.dtype in FLOATS
                else None
            )
            for n, t in kdef.outputs
        ],
        saved,
        eval_grad,
    )
    return {
        n: to_numpy(g)
        for (n, _), g, wanted in zip(inputs, input_grads, grad_inputs)
        if wanted and g is not None
    }


def ms_runtime(name, args, context):
    import madspace as ms

    return ms.FunctionRuntime(madspace_function(name, args), context)


def run_madspace(name, args, context=None, layout=None, device="cpu"):
    """layout: a function from a numpy array to the torch tensor to pass,
    default a C-contiguous copy; moved to device (keeping its strides)."""
    import torch

    kdef = REGISTRY[name]
    if context is None:
        context = device_context(device)
    runtime = ms_runtime(name, args, context)
    layout = layout or torch.tensor
    outs = runtime.call(
        [
            (
                torch.tensor(args[n], device=device)
                if t.single
                else _to_device(layout(args[n]), device)
            )
            for n, t in tensor_inputs(kdef)
        ]
    )
    return {n: to_numpy(o) for (n, _), o in zip(kdef.outputs, outs)}


def _to_device(tensor, device):
    """The tensor on device with the same strides (Tensor.to keeps them only for
    dense layouts)."""
    import torch

    if str(device) == "cpu":
        return tensor
    out = torch.empty_strided(
        tensor.shape, tensor.stride(), dtype=tensor.dtype, device=device
    )
    out.copy_(tensor)
    return out
