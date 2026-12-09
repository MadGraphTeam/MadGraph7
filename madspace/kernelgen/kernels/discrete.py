"""Discrete sampling, ported from src/kernels/discrete.hpp."""

from ..dsl import IS, Dim, F, I, fold, ftoi, generate, iconst, itof, kernel, where

n = Dim("n")
PROBS = F[n]


def prob_norm_of(probs):
    return fold(n, lambda i, norm: norm + probs[i], 0.0)


def safe(prob_norm):
    # where all probabilities are zero, a finite norm in the branches that the
    # outputs do not take, whose 0 / 0 would make their zero gradients NaN
    return where(prob_norm == 0.0, 1.0, prob_norm)


@kernel
def sample_discrete(r: F, option_count: I) -> {"output": I, "det": F}:
    opt_count_f = itof(option_count)
    option = ftoi(r * opt_count_f)
    return option, opt_count_f


@kernel
def sample_discrete_inverse(index: I, option_count: IS) -> {"r": F, "det": F}:
    opt_count_f, index_f = itof(option_count), itof(index)
    return (index_f + 0.5) / opt_count_f, 1.0 / opt_count_f


@kernel
def sample_discrete_probs(r: F, probs: PROBS) -> {"output": I, "det": F}:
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
    r: F, probs: PROBS, preferred: I
) -> {"output": I, "replaced": I}:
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
def sample_discrete_probs_inverse(index: I, probs: PROBS) -> {"r": F, "det": F}:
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


# as the C++ backward kernel, only the gradient of det: r_grad is not used
@sample_discrete_probs_inverse.backward
def _(index, probs, det_grad):
    prob_norm = prob_norm_of(probs)
    zero_norm = prob_norm == 0.0
    prob_norm = safe(prob_norm)
    prob = probs[index] / prob_norm
    return {
        "probs": generate(
            n,
            lambda i: where(
                zero_norm,
                0.0,
                (where(index == i, 1.0, 0.0) - prob) / prob_norm * det_grad,
            ),
        )
    }
