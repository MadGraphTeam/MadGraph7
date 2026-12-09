"""Neural-network kernels, ported from src/kernels/nn.hpp: the spline steps of
the normalizing flows and the softmax. The backward kernels of the splines are
generated, except for rqs_find_bin, whose loop state a generated one would
keep; softmax and softmax_prior keep only their output for the backward pass,
so theirs are written here."""

from ..dsl import (
    Dim,
    F,
    exp,
    fold,
    generate,
    iconst,
    itof,
    kernel,
    log1p,
    max,
    scan,
    sqrt,
    where,
)

LOG_TWO = 0.69314718055994530942
MIN_BIN_SIZE = 1e-3
MIN_DERIVATIVE = 1e-3

b = Dim("b")
n = Dim("n")


@kernel
def rqs_find_bin(
    input: F[...], in_sizes: F[..., b], out_sizes: F[..., b], derivatives: F[..., b + 1]
) -> dict(condition=F[..., 6]):
    low_mask = input < 0.0
    high_mask = input > 1.0
    input01 = where(high_mask, 1.0, where(low_mask, 0.0, input))
    bin_factor = 1.0 - MIN_BIN_SIZE * itof(b.value())

    def step(bin, loop_cumwidth, loop_cumheight, width, height, cumwidth, cumheight,
             derivative_unorm, derivative_plus_one_unorm):  # fmt: skip
        w = MIN_BIN_SIZE + bin_factor * in_sizes[bin]
        h = MIN_BIN_SIZE + bin_factor * out_sizes[bin]
        d = derivatives[bin]
        dp1 = derivatives[bin + 1]

        mask = input01 < loop_cumwidth
        return (
            loop_cumwidth + w,
            loop_cumheight + h,
            where(mask, width, w),
            where(mask, height, h),
            where(mask, cumwidth, loop_cumwidth),
            where(mask, cumheight, loop_cumheight),
            where(mask, derivative_unorm, d),
            where(mask, derivative_plus_one_unorm, dp1),
        )

    _, _, *condition = fold(b, step, *([0.0] * 8))
    return condition


@rqs_find_bin.backward
def rqs_find_bin_backward(input, in_sizes, condition_grad):
    # hand-written: a generated one would keep the cumulative widths of the
    # loop. Unlike the C++ kernel, the bins are selected in a second loop
    # instead of by scatter_add, and for an input clamped to 1 the last bin
    # does not get the gradient of cumwidth (cumwidth does not contain it).
    width_grad = condition_grad[0]
    height_grad = condition_grad[1]
    cumwidth_grad = condition_grad[2]
    cumheight_grad = condition_grad[3]
    derivative_unorm_grad = condition_grad[4]
    derivative_plus_one_unorm_grad = condition_grad[5]
    low_mask = input < 0.0
    high_mask = input > 1.0
    input01 = where(high_mask, 1.0, where(low_mask, 0.0, input))
    bin_factor = 1.0 - MIN_BIN_SIZE * itof(b.value())

    def step(bin, loop_cumwidth, selected_bin):
        w = MIN_BIN_SIZE + bin_factor * in_sizes[bin]
        mask = input01 < loop_cumwidth
        return loop_cumwidth + w, where(mask, selected_bin, bin)

    _, selected_bin = fold(b, step, 0.0, iconst(0))

    def size_grads(bin, sel_grad, cum_grad):
        return where(
            bin == selected_bin,
            bin_factor * sel_grad,
            where(bin < selected_bin, bin_factor * cum_grad, 0.0),
        )

    def derivative_grads(bin):
        return where(
            bin == selected_bin,
            derivative_unorm_grad,
            where(bin == selected_bin + 1, derivative_plus_one_unorm_grad, 0.0),
        )

    return dict(
        input=None,
        in_sizes=generate(b, lambda bin: size_grads(bin, width_grad, cumwidth_grad)),
        out_sizes=generate(b, lambda bin: size_grads(bin, height_grad, cumheight_grad)),
        derivatives=generate(b + 1, derivative_grads),
    )


def softplus_derivative(derivative_unorm):
    softplus_scale = LOG_TWO + MIN_DERIVATIVE
    return (
        where(derivative_unorm > 20.0, derivative_unorm, log1p(exp(derivative_unorm)))
        + MIN_DERIVATIVE
    ) / softplus_scale


def rqs_forward_values(input, condition):
    width, height, cumwidth, cumheight = condition[:4]
    derivative_unorm, derivative_plus_one_unorm = condition[4:]
    derivative = softplus_derivative(derivative_unorm)
    derivative_plus_one = softplus_derivative(derivative_plus_one_unorm)

    low_mask = input < 0.0
    high_mask = input > 1.0
    clamp = low_mask | high_mask
    input01 = where(high_mask, 1.0, where(low_mask, 0.0, input))

    delta = height / width
    input_diff = input01 - cumwidth
    theta = input_diff / width
    one_minus_theta = 1.0 - theta
    theta_theta = theta * theta
    theta_one_minus_theta = theta * one_minus_theta
    numerator = height * (delta * theta_theta + derivative * theta_one_minus_theta)
    two_delta = 2.0 * delta
    denominator = (
        delta + (derivative + derivative_plus_one - two_delta) * theta_one_minus_theta
    )
    out = cumheight + numerator / denominator
    output_value = where(clamp, input, out)

    derivative_numerator = (
        delta
        * delta
        * (
            derivative_plus_one * theta_theta
            + two_delta * theta_one_minus_theta
            + derivative * one_minus_theta * one_minus_theta
        )
    )
    det_value = where(clamp, 1.0, derivative_numerator / (denominator * denominator))
    return output_value, det_value


@kernel
def rqs_forward(input: F[...], condition: F[..., 6]) -> dict(output=F[...], det=F[...]):
    return rqs_forward_values(input, condition)


def rqs_inverse_values(input, condition):
    height, width, cumheight, cumwidth = condition[:4]
    derivative_unorm, derivative_plus_one_unorm = condition[4:]
    derivative = softplus_derivative(derivative_unorm)
    derivative_plus_one = softplus_derivative(derivative_plus_one_unorm)

    low_mask = input < 0.0
    high_mask = input > 1.0
    clamp = low_mask | high_mask
    input01 = where(high_mask, 1.0, where(low_mask, 0.0, input))

    delta = height / width
    two_delta = 2.0 * delta
    input_diff = input01 - cumheight
    d_sum = derivative + derivative_plus_one - two_delta
    tmp = input_diff * d_sum
    a = tmp + height * (delta - derivative)
    b_ = height * derivative - tmp
    c = delta * input_diff
    discriminant = b_ * b_ + 4.0 * a * c
    theta = 2.0 * c / (b_ + sqrt(discriminant))
    out = cumwidth + theta * width
    output_value = where(clamp, input, out)

    one_minus_theta = 1.0 - theta
    theta_one_minus_theta = theta * one_minus_theta
    denominator = delta + d_sum * theta_one_minus_theta
    derivative_numerator = (
        delta
        * delta
        * (
            derivative_plus_one * theta * theta
            + two_delta * theta_one_minus_theta
            + derivative * one_minus_theta * one_minus_theta
        )
    )
    det_value = where(clamp, 1.0, denominator * denominator / derivative_numerator)
    return output_value, det_value


@kernel
def rqs_inverse(input: F[...], condition: F[..., 6]) -> dict(output=F[...], det=F[...]):
    return rqs_inverse_values(input, condition)


def _softmax_backward(output, output_grad):
    grad_sum = fold(n, lambda i, s: s + output[i] * output_grad[i], 0.0)
    return generate(n, lambda i: output[i] * (output_grad[i] - grad_sum))


@kernel
def softmax(input: F[..., n]) -> dict(output=F[..., n]):
    # the maximum cancels in the result, it only keeps exp from overflowing
    in_max = fold(n, lambda i, m: max(input[i], m), 0.0)

    def step(i, norm):
        exp_in = exp(input[i] - in_max)
        return (norm + exp_in,), exp_in

    # the output holds the unnormalized values until they are divided by norm
    (norm,), exp_in = scan(n, step, (0.0,), into="output")
    return generate(n, lambda i: exp_in[i] / norm)


@softmax.backward
def softmax_backward(output, output_grad):
    return _softmax_backward(output, output_grad)


@kernel
def softmax_prior(input: F[n], prior: F[n]) -> dict(output=F[n]):
    # TODO: solve exp->inf issue
    def step(i, norm):
        unnorm_prob = exp(input[i]) * prior[i]
        return (norm + unnorm_prob,), unnorm_prob

    (norm,), unnorm_prob = scan(n, step, (0.0,), into="output")
    return generate(n, lambda i: unnorm_prob[i] / norm)


@softmax_prior.backward
def softmax_prior_backward(output, output_grad):
    # TODO: also gradient for prior?
    return _softmax_backward(output, output_grad), None
