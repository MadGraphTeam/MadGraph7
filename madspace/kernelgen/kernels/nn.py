"""Neural-network kernels, ported from the C++ kernels (formerly src/kernels/nn.hpp):
the spline steps of the normalizing flows and the softmax. The backward kernels of the
splines are written here, as the generated ones were slower; softmax and softmax_prior
keep only their output for the backward pass, so theirs are written here too."""

from ..dsl import (
    WRITTEN,
    Dim,
    Float,
    Float32,
    Int,
    Output,
    Size,
    erf,
    exp,
    expm1,
    fold,
    generate,
    iconst,
    itof,
    kernel,
    log1p,
    loop,
    max,
    scan,
    sqrt,
    tanh,
    to_float32,
    to_float64,
    where,
)

LOG_TWO = 0.69314718055994530942
SQRT_HALF = 0.70710678118654752440
TWO_DIV_SQRT_PI = 1.12837916709551257390
MIN_BIN_SIZE = 1e-3
MIN_DERIVATIVE = 1e-3

b = Dim("b")
n = Dim("n")


@kernel
def rqs_find_bin(
    input: Float[...],
    in_sizes: Float[..., b],
    out_sizes: Float[..., b],
    derivatives: Float[..., b + 1],
) -> dict(condition=Float[..., 6]):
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

    in_sizes_grad = Output("in_sizes_grad")
    out_sizes_grad = Output("out_sizes_grad")
    derivatives_grad = Output("derivatives_grad")
    # derivatives[selected_bin + 1], the last one for the last bin
    plus_one_grad = lambda bin: where(  # noqa: E731
        bin == selected_bin + 1, derivative_plus_one_unorm_grad, 0.0
    )

    # one loop for the three gradients
    def bin_grads(bin):
        selected, below = bin == selected_bin, bin < selected_bin

        def size_grad(sel_grad, cum_grad):
            return where(
                selected,
                bin_factor * sel_grad,
                where(below, bin_factor * cum_grad, 0.0),
            )

        in_sizes_grad.add(bin, size_grad(width_grad, cumwidth_grad))
        out_sizes_grad.add(bin, size_grad(height_grad, cumheight_grad))
        derivatives_grad.add(
            bin, where(selected, derivative_unorm_grad, plus_one_grad(bin))
        )

    loop(b, bin_grads)
    derivatives_grad.add(b.value(), plus_one_grad(b.value()))
    return dict(input=None, in_sizes=WRITTEN, out_sizes=WRITTEN, derivatives=WRITTEN)


# The activations are instantiated in float32 and float64. Python numbers take
# the precision of the kernel, so float32 code does not get promoted to double.
#
# Each activation has the value functions forward(x) and backward(x, y, g), the
# latter the input gradient for the input x, the output y and the output
# gradient g. The element-wise kernels and the matmuls with a fused activation
# (still C++) share them, so that both round alike.
PRECISIONS = ("float32", "float64")
X = Float[...]


def relu_forward(x):
    return where(x < 0.0, 0.0, x)


def relu_backward(x, y, g):
    return where(x < 0.0, 0.0, g)


def leaky_relu_forward(x):
    return where(x < 0.0, x * 0.01, x)


def leaky_relu_backward(x, y, g):
    return where(x < 0.0, g * 0.01, g)


def elu_forward(x):
    return where(x < 0.0, expm1(x), x)


def elu_backward(x, y, g):
    return where(x < 0.0, g * exp(x), g)


def gelu_forward(x):
    return 0.5 * x * (1.0 + erf(SQRT_HALF * x))


def gelu_backward(x, y, g):
    cdf = 0.5 * (1.0 + erf(SQRT_HALF * x))
    pdf = (0.5 * SQRT_HALF * TWO_DIV_SQRT_PI) * exp(-0.5 * x * x)
    return g * (cdf + x * pdf)


# the backward pass uses the output
def sigmoid_forward(x):
    return 1.0 / (1.0 + exp(-x))


def sigmoid_backward(x, y, g):
    return g * y * (1.0 - y)


def softplus_forward(x):
    return where(x < 20.0, log1p(exp(x)), x)


def softplus_backward(x, y, g):
    z = exp(x)
    return where(x < 20.0, g * z / (1.0 + z), g)


@kernel(name="relu", precisions=PRECISIONS)
def relu(in1: X) -> {"out": X}:
    return relu_forward(in1)


@relu.backward
def relu_bw(in1, out_grad):
    return relu_backward(in1, in1, out_grad)


@kernel(name="leaky_relu", precisions=PRECISIONS)
def leaky_relu(in1: X) -> {"out": X}:
    return leaky_relu_forward(in1)


@leaky_relu.backward
def leaky_relu_bw(in1, out_grad):
    return leaky_relu_backward(in1, in1, out_grad)


@kernel(name="elu", precisions=PRECISIONS)
def elu(in1: X) -> {"out": X}:
    return elu_forward(in1)


@elu.backward
def elu_bw(in1, out_grad):
    return elu_backward(in1, in1, out_grad)


@kernel(name="gelu", precisions=PRECISIONS)
def gelu(in1: X) -> {"out": X}:
    return gelu_forward(in1)


@gelu.backward
def gelu_bw(in1, out_grad):
    return gelu_backward(in1, in1, out_grad)


@kernel(name="sigmoid", precisions=PRECISIONS)
def sigmoid(in1: X) -> {"out": X}:
    return sigmoid_forward(in1)


@sigmoid.backward
def sigmoid_bw(out, out_grad):
    return sigmoid_backward(out, out, out_grad)


@kernel(name="softplus", precisions=PRECISIONS)
def softplus(in1: X) -> {"out": X}:
    return softplus_forward(in1)


@softplus.backward
def softplus_bw(in1, out_grad):
    return softplus_backward(in1, in1, out_grad)


@kernel(name="scaled_tanh", precisions=PRECISIONS)
def scaled_tanh(in1: X) -> {"out": X}:
    return 4.0 * tanh(in1 / 4.0)


@scaled_tanh.backward
def scaled_tanh_bw(out, out_grad):
    y_scaled = out / 4.0
    return out_grad * (1.0 - y_scaled) * (1.0 + y_scaled)


# Precision conversions


@kernel
def convert_float32(in1: X) -> {"out": Float32[...]}:
    return to_float32(in1)


@kernel
def convert_float64(in1: Float32[...]) -> {"out": X}:
    return to_float64(in1)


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
def rqs_forward(
    input: Float[...], condition: Float[..., 6]
) -> dict(output=Float[...], det=Float[...]):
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
def rqs_inverse(
    input: Float[...], condition: Float[..., 6]
) -> dict(output=Float[...], det=Float[...]):
    return rqs_inverse_values(input, condition)


# the same, with the output also written in single precision; the gradient of
# the single-precision copy of the output adds to the output gradient
@kernel
def rqs_forward_with_float32(
    input: Float[...], condition: Float[..., 6]
) -> dict(output=Float[...], det=Float[...], output32=Float32[...]):
    output, det = rqs_forward_values(input, condition)
    return output, det, to_float32(output)


@kernel
def rqs_inverse_with_float32(
    input: Float[...], condition: Float[..., 6]
) -> dict(output=Float[...], det=Float[...], output32=Float32[...]):
    output, det = rqs_inverse_values(input, condition)
    return output, det, to_float32(output)


# Hand-written backward kernels of the splines, as the C++ kernels had: the
# generated ones were 10-40% slower (they keep more of the forward values live
# and do not share the subexpressions of the adjoints). They recompute the
# forward values from the stored input and condition.


def _softplus_parts(derivative_unorm):
    """The derivative of a bin edge and the factor of its gradient with respect
    to the unnormalized one (the sigmoid divided by the softplus scale)."""
    softplus_scale = LOG_TWO + MIN_DERIVATIVE
    large = derivative_unorm > 20.0
    exp_d = exp(derivative_unorm)
    derivative = (
        where(large, derivative_unorm, log1p(exp_d)) + MIN_DERIVATIVE
    ) / softplus_scale
    grad_factor = where(large, 1.0, exp_d / (1.0 + exp_d)) / softplus_scale
    return derivative, grad_factor


def _clamp_parts(input):
    low_mask = input < 0.0
    high_mask = input > 1.0
    return low_mask | high_mask, where(high_mask, 1.0, where(low_mask, 0.0, input))


def _rqs_condition_grad(clamp, grads):
    return [where(clamp, 0.0, g) for g in grads]


def _rqs_forward_backward(input, condition, output_grad, det_grad):
    width, height, cumwidth, cumheight = condition[:4]
    derivative, derivative_factor = _softplus_parts(condition[4])
    derivative_plus_one, derivative_plus_one_factor = _softplus_parts(condition[5])
    clamp, input01 = _clamp_parts(input)

    delta = height / width
    input_diff = input01 - cumwidth
    theta = input_diff / width
    one_minus_theta = 1.0 - theta
    theta_theta = theta * theta
    theta_one_minus_theta = theta * one_minus_theta
    tmp3 = delta * theta_theta + derivative * theta_one_minus_theta
    numerator = height * tmp3
    two_delta = 2.0 * delta
    tmp5 = derivative + derivative_plus_one - two_delta
    denominator = delta + tmp5 * theta_one_minus_theta
    tmp8 = delta * delta
    tmp11 = derivative * one_minus_theta
    tmp14 = (
        derivative_plus_one * theta_theta
        + two_delta * theta_one_minus_theta
        + tmp11 * one_minus_theta
    )
    inv_denominator = 1.0 / denominator
    inv_denominator2 = inv_denominator * inv_denominator

    # det = tmp8 * tmp14 / denominator^2
    grad_derivative_numerator = det_grad * inv_denominator2
    grad_denominator = (
        -2.0 * grad_derivative_numerator * tmp8 * tmp14 * inv_denominator
    )
    grad_tmp14 = tmp8 * grad_derivative_numerator
    grad_delta = 2.0 * delta * tmp14 * grad_derivative_numerator
    grad_tmp11 = one_minus_theta * grad_tmp14
    grad_one_minus_theta = tmp11 * grad_tmp14 + derivative * grad_tmp11
    grad_derivative = one_minus_theta * grad_tmp11
    grad_two_delta = theta_one_minus_theta * grad_tmp14
    grad_theta_one_minus_theta = two_delta * grad_tmp14
    grad_derivative_plus_one = theta_theta * grad_tmp14
    grad_theta_theta = derivative_plus_one * grad_tmp14

    # output = cumheight + numerator / denominator
    grad_numerator = output_grad * inv_denominator
    grad_denominator = grad_denominator - numerator * grad_numerator * inv_denominator
    grad_delta = grad_delta + grad_denominator
    grad_tmp5 = theta_one_minus_theta * grad_denominator
    grad_theta_one_minus_theta = grad_theta_one_minus_theta + tmp5 * grad_denominator
    grad_two_delta = grad_two_delta - grad_tmp5
    grad_derivative = grad_derivative + grad_tmp5
    grad_derivative_plus_one = grad_derivative_plus_one + grad_tmp5
    grad_delta = grad_delta + 2.0 * grad_two_delta
    grad_height = tmp3 * grad_numerator
    grad_tmp3 = height * grad_numerator
    grad_derivative = grad_derivative + theta_one_minus_theta * grad_tmp3
    grad_theta_one_minus_theta = (
        grad_theta_one_minus_theta + derivative * grad_tmp3
    )
    grad_delta = grad_delta + theta_theta * grad_tmp3
    grad_theta_theta = grad_theta_theta + delta * grad_tmp3
    grad_one_minus_theta = grad_one_minus_theta + theta * grad_theta_one_minus_theta
    grad_theta = (
        one_minus_theta * grad_theta_one_minus_theta
        + 2.0 * theta * grad_theta_theta
        - grad_one_minus_theta
    )
    inv_width = 1.0 / width
    grad_input_diff = grad_theta * inv_width
    grad_width = -(theta * grad_theta + delta * grad_delta) * inv_width
    grad_height = grad_height + grad_delta * inv_width

    input_grad = where(clamp, output_grad, grad_input_diff)
    return input_grad, _rqs_condition_grad(
        clamp,
        [
            grad_width,
            grad_height,
            -grad_input_diff,
            output_grad,
            derivative_factor * grad_derivative,
            derivative_plus_one_factor * grad_derivative_plus_one,
        ],
    )


def _rqs_inverse_backward(input, condition, output_grad, det_grad):
    height, width, cumheight, cumwidth = condition[:4]
    derivative, derivative_factor = _softplus_parts(condition[4])
    derivative_plus_one, derivative_plus_one_factor = _softplus_parts(condition[5])
    clamp, input01 = _clamp_parts(input)

    delta = height / width
    two_delta = 2.0 * delta
    tmp2 = derivative + derivative_plus_one - two_delta
    input_diff = input01 - cumheight
    tmp3 = input_diff * tmp2
    tmp4 = delta - derivative
    a = tmp3 + height * tmp4
    b_ = height * derivative - tmp3
    c = delta * input_diff
    tmp8 = 4.0 * a
    tmp11 = sqrt(b_ * b_ + tmp8 * c)
    tmp12 = b_ + tmp11
    inv_tmp12 = 1.0 / tmp12
    theta = 2.0 * c * inv_tmp12

    one_minus_theta = 1.0 - theta
    theta_one_minus_theta = theta * one_minus_theta
    denominator = delta + tmp2 * theta_one_minus_theta
    tmp15 = delta * delta
    tmp16 = derivative_plus_one * theta
    tmp20 = derivative * one_minus_theta
    tmp22 = tmp16 * theta + two_delta * theta_one_minus_theta + tmp20 * one_minus_theta
    derivative_numerator = tmp15 * tmp22
    inv_derivative_numerator = 1.0 / derivative_numerator

    # det = denominator^2 / derivative_numerator
    grad_tmp23 = det_grad * inv_derivative_numerator
    grad_derivative_numerator = (
        -grad_tmp23 * denominator * denominator * inv_derivative_numerator
    )
    grad_denominator = 2.0 * grad_tmp23 * denominator
    grad_tmp22 = tmp15 * grad_derivative_numerator
    grad_tmp20 = one_minus_theta * grad_tmp22
    grad_one_minus_theta = tmp20 * grad_tmp22 + derivative * grad_tmp20
    grad_derivative = one_minus_theta * grad_tmp20
    grad_two_delta = theta_one_minus_theta * grad_tmp22
    grad_theta_one_minus_theta = two_delta * grad_tmp22
    grad_tmp16 = theta * grad_tmp22
    grad_theta = tmp16 * grad_tmp22 + derivative_plus_one * grad_tmp16
    grad_derivative_plus_one = theta * grad_tmp16
    grad_delta = 2.0 * delta * tmp22 * grad_derivative_numerator + grad_denominator
    grad_tmp2 = theta_one_minus_theta * grad_denominator
    grad_theta_one_minus_theta = grad_theta_one_minus_theta + tmp2 * grad_denominator
    grad_one_minus_theta = grad_one_minus_theta + theta * grad_theta_one_minus_theta
    grad_theta = (
        grad_theta
        + one_minus_theta * grad_theta_one_minus_theta
        - grad_one_minus_theta
        + width * output_grad
    )

    # output = cumwidth + theta * width, theta = 2 c / (b + sqrt(b^2 + 4 a c))
    grad_width = theta * output_grad
    grad_tmp10 = grad_theta * inv_tmp12
    grad_tmp12 = -theta * grad_tmp10
    grad_discriminant = 0.5 * grad_tmp12 / tmp11
    grad_c = 2.0 * grad_tmp10 + tmp8 * grad_discriminant
    grad_a = 4.0 * c * grad_discriminant
    grad_b = grad_tmp12 + 2.0 * b_ * grad_discriminant
    grad_delta = grad_delta + input_diff * grad_c
    grad_input_diff = delta * grad_c
    grad_tmp3 = grad_a - grad_b
    grad_height = derivative * grad_b + tmp4 * grad_a
    grad_tmp4 = height * grad_a
    grad_delta = grad_delta + grad_tmp4
    grad_derivative = grad_derivative + height * grad_b - grad_tmp4
    grad_input_diff = grad_input_diff + tmp2 * grad_tmp3
    grad_tmp2 = grad_tmp2 + input_diff * grad_tmp3
    grad_delta = grad_delta - 2.0 * grad_tmp2 + 2.0 * grad_two_delta
    grad_derivative = grad_derivative + grad_tmp2
    grad_derivative_plus_one = grad_derivative_plus_one + grad_tmp2
    inv_width = 1.0 / width
    grad_height = grad_height + grad_delta * inv_width
    grad_width = grad_width - delta * grad_delta * inv_width

    input_grad = where(clamp, output_grad, grad_input_diff)
    return input_grad, _rqs_condition_grad(
        clamp,
        [
            grad_height,
            grad_width,
            -grad_input_diff,
            output_grad,
            derivative_factor * grad_derivative,
            derivative_plus_one_factor * grad_derivative_plus_one,
        ],
    )


@rqs_forward.backward
def rqs_forward_backward(input, condition, output_grad, det_grad):
    input_grad, condition_grad = _rqs_forward_backward(
        input, condition, output_grad, det_grad
    )
    return dict(input=input_grad, condition=condition_grad)


@rqs_inverse.backward
def rqs_inverse_backward(input, condition, output_grad, det_grad):
    input_grad, condition_grad = _rqs_inverse_backward(
        input, condition, output_grad, det_grad
    )
    return dict(input=input_grad, condition=condition_grad)


@rqs_forward_with_float32.backward
def rqs_forward_with_float32_backward(
    input, condition, output_grad, det_grad, output32_grad
):
    input_grad, condition_grad = _rqs_forward_backward(
        input, condition, output_grad + to_float64(output32_grad), det_grad
    )
    return dict(input=input_grad, condition=condition_grad)


@rqs_inverse_with_float32.backward
def rqs_inverse_with_float32_backward(
    input, condition, output_grad, det_grad, output32_grad
):
    input_grad, condition_grad = _rqs_inverse_backward(
        input, condition, output_grad + to_float64(output32_grad), det_grad
    )
    return dict(input=input_grad, condition=condition_grad)


def _softmax_backward(output, output_grad):
    grad_sum = fold(n, lambda i, s: s + output[i] * output_grad[i], 0.0)
    return generate(n, lambda i: output[i] * (output_grad[i] - grad_sum))


@kernel
def softmax(input: Float[..., n]) -> dict(output=Float[..., n]):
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
def softmax_prior(input: Float[n], prior: Float[n]) -> dict(output=Float[n]):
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


@kernel
def one_hot(index: Int, option_count: Size[Dim("n")]) -> {"output": Float[Dim("n")]}:
    return generate(Dim("n"), lambda i: where(i == index, 1.0, 0.0))
