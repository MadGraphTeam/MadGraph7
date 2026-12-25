"""Discrete sampling, ported from the C++ kernels (formerly
src/kernels/discrete.hpp)."""

from ..dsl import (
    Dim,
    Float,
    Int,
    SingleInt,
    fold,
    ftoi,
    generate,
    iconst,
    itof,
    kernel,
    where,
)

n = Dim("n")
PROBS = Float[n]


def prob_norm_of(probs):
    return fold(n, lambda i, norm: norm + probs[i], 0.0)


def safe(prob_norm):
    # where all probabilities are zero, a finite norm in the branches that the
    # outputs do not take, whose 0 / 0 would make their zero gradients NaN
    return where(prob_norm == 0.0, 1.0, prob_norm)


@kernel
def sample_discrete(r: Float, option_count: Int) -> {"output": Int, "det": Float}:
    opt_count_f = itof(option_count)
    option = ftoi(r * opt_count_f)
    return option, opt_count_f


@kernel
def sample_discrete_inverse(
    index: Int, option_count: SingleInt
) -> {"r": Float, "det": Float}:
    opt_count_f, index_f = itof(option_count), itof(index)
    return (index_f + 0.5) / opt_count_f, 1.0 / opt_count_f


@kernel
def sample_discrete_probs(r: Float, probs: PROBS) -> {"output": Int, "det": Float}:
    prob_norm = safe(prob_norm_of(probs))

    def step(i, cum_prob, prob_out, option):
        prob = probs[i] / prob_norm
        # never sample entry with zero probability
        # return first one with probability 1 if all probs are zero
        mask = (r < cum_prob) | (probs[i] == 0.0)
        return cum_prob + prob, where(mask, prob_out, prob), where(mask, option, i)

    _, prob_out, option = fold(n, step, 0.0, 1.0, iconst(0))
    return option, 1.0 / prob_out


@kernel
def sample_discrete_probs_reuse(
    r: Float, probs: PROBS, preferred: Int
) -> {"output": Int, "replaced": Int}:
    def totals(i, norm, eligible):
        eligible = where((preferred == i) & (probs[i] > 0.0), iconst(1), eligible)
        return norm + probs[i], eligible

    norm, eligible = fold(n, totals, 0.0, iconst(0))

    def step(i, cumulative, fallback):
        keep = (r < cumulative) | (probs[i] == 0.0)
        return cumulative + probs[i] / norm, where(keep, fallback, i)

    _, fallback = fold(n, step, 0.0, iconst(0))
    return (
        where(eligible != 0, preferred, fallback),
        where(eligible != 0, iconst(0), iconst(1)),
    )


@kernel
def sample_discrete_probs_inverse(
    index: Int, probs: PROBS
) -> {"r": Float, "det": Float}:
    prob_norm = prob_norm_of(probs)
    norm = safe(prob_norm)

    def step(i, cum_prob, random, prob_out):
        prob = probs[i] / norm
        mask = index == i
        random = where(mask, cum_prob + 0.5 * prob, random)
        return cum_prob + prob, random, where(mask, prob, prob_out)

    _, random, prob_out = fold(n, step, 0.0, 0.0, 0.0)
    zero_norm = prob_norm == 0.0
    return where(zero_norm, 0.5, random), where(zero_norm, 1.0, prob_out)


# r = (sum_{i<k} p_i + p_k / 2) / N and det = p_k / N for the index k and the
# norm N = sum_i p_i, so d r / d p_i = ([i < k] + [i = k] / 2 - r) / N and
# d det / d p_i = ([i = k] - det) / N
@sample_discrete_probs_inverse.backward
def _(index, probs, r_grad, det_grad):
    prob_norm = prob_norm_of(probs)
    zero_norm = prob_norm == 0.0
    prob_norm = safe(prob_norm)
    prob = probs[index] / prob_norm
    cum_below = fold(n, lambda i, cum: where(i < index, cum + probs[i], cum), 0.0)
    r = (cum_below + 0.5 * probs[index]) / prob_norm

    def grad(i):
        r_part = where(i < index, 1.0, where(index == i, 0.5, 0.0)) - r
        det_part = where(index == i, 1.0, 0.0) - prob
        return where(
            zero_norm, 0.0, (r_part * r_grad + det_part * det_grad) / prob_norm
        )

    return {"probs": generate(n, grad)}
