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

from kernelgen import autodiff, backend_numpy, kernels  # noqa: E402,F401
from kernelgen.dsl import REGISTRY  # noqa: E402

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


def make_inputs(name, n, seed=1, massless=0.2):
    """Physical inputs for one kernel: batched arrays (n, ...) and singles without
    batch dimension. `massless` is the fraction of exactly massless particles."""
    rng = np.random.default_rng(seed)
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


def madspace_function(name):
    """A madspace Function that runs the one instruction `name`."""
    import madspace as ms

    kdef = REGISTRY[name]

    def mtype(t):
        if t.single:
            return ms.Type(ms.DataType.float64, ms.BatchSize.one, list(t.shape))
        return ms.Type(ms.DataType.float64, ms.batch_size, list(t.shape))

    fb = ms.FunctionBuilder(
        ms.NamedTypes([(n, mtype(t)) for n, t in kdef.inputs]),
        ms.NamedTypes([(n, mtype(t)) for n, t in kdef.outputs]),
    )
    outs = getattr(fb, name)(*[fb.input(i) for i in range(len(kdef.inputs))])
    if len(kdef.outputs) == 1:
        outs = [outs]
    for i, out in enumerate(outs):
        fb.output(i, out)
    return fb.function()


def run_madspace(name, args, context=None):
    import torch

    import madspace as ms

    kdef = REGISTRY[name]
    if context is None:
        context = ms.Context(ms.cpu_device(), 1)
    runtime = ms.FunctionRuntime(madspace_function(name), context)
    outs = runtime.call([torch.tensor(args[n]) for n, _ in kdef.inputs])
    return {
        n: torch.from_dlpack(o).numpy().copy() for (n, _), o in zip(kdef.outputs, outs)
    }
