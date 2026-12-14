"""PDF and alpha_s interpolation, ported from the C++ kernels (formerly
src/kernels/pdf.hpp). The branches of the C++ kernels are when() here, loops of 0 or 1
iterations, so that the extrapolations run only for the points outside of the grid; like
the C++ kernels (vectorized: False) these have no vector code."""

from ..dsl import (
    WRITTEN,
    Dim,
    Float,
    Int,
    Output,
    SingleFloat,
    exp,
    fabs,
    iconst,
    kernel,
    log,
    loop,
    max,
    search,
    when,
    where,
)

n, a, b, c, d = Dim("n"), Dim("a"), Dim("b"), Dim("c"), Dim("d")


def binary_search(x, knots):
    """(index, x_low, x_high) of the segment of the knots that contains x, by the
    bisection of the C++ code (search), index 0 if there is none (x not a
    number, where the kernels give zero)."""
    index = search(x, knots)
    return index, knots[index], knots[index + 1]


def pdf_basis(t_logx, t_logq2):
    """The 16 basis functions of the bicubic interpolation of a grid segment at
    the positions t_logx and t_logq2 within it, in the order of the
    coefficients."""
    t_logx_2 = t_logx * t_logx
    t_logx_3 = t_logx_2 * t_logx
    t_logq2_2 = t_logq2 * t_logq2
    t_logq2_3 = t_logq2_2 * t_logq2

    q2_basis = [
        2 * t_logq2_3 - 3 * t_logq2_2 + 1,
        -2 * t_logq2_3 + 3 * t_logq2_2,
        t_logq2_3 - 2 * t_logq2_2 + t_logq2,
        t_logq2_3 - t_logq2_2,
    ]
    values = []
    for q2_b in q2_basis:
        values += [q2_b * t_logx_3, q2_b * t_logx_2, q2_b * t_logx, q2_b]
    return values


def pdf_segment(grid_coeffs, pid_index, node, values):
    result = 0.0
    for j in range(16):
        result = result + values[j] * grid_coeffs[j][pid_index][node]
    return result


def pdf_extrapolate_linear(u, y_low, y_high):
    """_extrapolateLinear of the continuation extrapolator of LHAPDF: the value
    at u = (log x - log x_low) / (log x_high - log x_low) from those at x_low and
    x_high, linear in log x, of log y where both values are above 1e-3 (which
    keeps y positive) and of y otherwise."""
    positive = (y_low > 1e-3) & (y_high > 1e-3)
    log_low = log(where(positive, y_low, 1.0))
    log_high = log(where(positive, y_high, 1.0))
    return where(
        positive, exp(log_low + u * (log_high - log_low)), y_low + u * (y_high - y_low)
    )


# The densities outside of the grid, as the continuation extrapolator of LHAPDF
# (ContinuationExtrapolator, its default): below the first x knot linear in
# log x from the first two x knots (of log xf where both values are above 1e-3,
# else of xf), above the last Q^2 knot linear in log Q^2 from the last two, both
# at once first in Q^2 and then in x, and below the first Q^2 knot
#
#   xf(Q^2) = xf(Q0^2) r^(g r + 1 - r),  r = Q^2 / Q0^2,
#
# with the anomalous dimension g = d log xf / d log Q^2 at Q0^2 (from the value
# at 1.01 Q0^2, at least -2.5, and 1 where |xf(Q0^2)| < 1e-5), which goes over
# into xf(Q0^2) r for Q^2 << Q0^2. Above the last x knot, where LHAPDF stops
# with an error, and for x or Q that is not positive the density is zero. It
# takes the bicubic at up to two points in x (a and b) and two in Q^2 (c and d):
# the point itself, below the grid x_min and the second x knot (t = 0 and 1 of
# the first segment), above it Q^2_max and the knot before it (t = 1 and 0 of
# the last segment), and below it Q^2_min and 1.01 Q^2_min. Each point takes
# only the bicubics and the continuation of its own region, in a branch, since
# the logarithms and exponentials of the continuations cost far more than the
# bicubics.
def pdf_outside_grid(x, q, pid_indices, grid_logx, grid_logq2, grid_coeffs, pdf):
    logx, logq2 = log(x), log(q * q)
    x_index, logx_low, logx_high = binary_search(logx, grid_logx)
    q2_index, logq2_low, logq2_high = binary_search(logq2, grid_logq2)

    x_knots, q2_knots = a.value() - 2, b.value() - 2
    below_x, above_x = x_index == 0, x_index == x_knots
    below_q2, above_q2 = q2_index == 0, q2_index == q2_knots
    # zero above the grid in x, and for x or q that is not positive (as in
    # the padding of a batch), where the logarithms above are not finite
    zero = above_x | ~(x > 0.0) | ~(q > 0.0)
    when(zero, lambda: loop(n, lambda i: pdf.set(i, 0.0)))

    def extrapolate():
        logx_min, logx_min_1 = grid_logx[1], grid_logx[2]
        logq2_min = grid_logq2[1]
        logq2_max, logq2_max_1 = grid_logq2[q2_knots], grid_logq2[q2_knots - 1]

        x_segment = where(below_x, iconst(1), x_index)
        t_x = (logx - logx_low) / (logx_high - logx_low)
        t_a = where(below_x, 0.0, t_x)
        t_b = 1.0

        q2_segment_c = where(
            below_q2, iconst(1), where(above_q2, q2_knots - 1, q2_index)
        )
        t_q2 = (logq2 - logq2_low) / (logq2_high - logq2_low)
        t_c = where(below_q2, 0.0, where(above_q2, 1.0, t_q2))
        log_r = logq2 - logq2_min

        def below_grid_q2():
            logq2_min_1 = logq2_min + log(1.01)
            q2_segment_d, logq2_d_low, logq2_d_high = binary_search(
                logq2_min_1, grid_logq2
            )
            t_d = (logq2_min_1 - logq2_d_low) / (logq2_d_high - logq2_d_low)
            return q2_segment_d, t_d, exp(log_r)

        q2_segment_d, t_d, r = when(below_q2, below_grid_q2, q2_segment_c, 0.0, 0.0)

        # the second x point (b) only below the grid in x, the second Q^2 point (d)
        # only below or above it in Q^2
        need_b, need_d = below_x, below_q2 | above_q2
        zeros = (0.0,) * 16
        basis_ac = pdf_basis(t_a, t_c)
        basis_bc = when(need_b, lambda: tuple(pdf_basis(t_b, t_c)), *zeros)
        basis_ad = when(need_d, lambda: tuple(pdf_basis(t_a, t_d)), *zeros)
        basis_bd = when(need_b & need_d, lambda: tuple(pdf_basis(t_b, t_d)), *zeros)
        row = a.value() - 1
        node_c = row * q2_segment_c + x_segment
        node_d = row * q2_segment_d + x_segment

        u_x = (logx - logx_min) / (logx_min_1 - logx_min)
        u_q2 = (logq2 - logq2_max) / (logq2_max_1 - logq2_max)

        def pid(i):
            pid_index = pid_indices[i]

            def segment(node, basis):
                return lambda: pdf_segment(grid_coeffs, pid_index, node, basis)

            f_ac = segment(node_c, basis_ac)()
            f_bc = when(need_b, segment(node_c, basis_bc), 0.0)
            f_ad = when(need_d, segment(node_d, basis_ad), 0.0)
            f_bd = when(need_b & need_d, segment(node_d, basis_bd), 0.0)

            # in Q^2 within the grid, and below it at Q^2_min
            f_c = when(below_x, lambda: pdf_extrapolate_linear(u_x, f_ac, f_bc), f_ac)

            def below():
                # and at 1.01 Q^2_min
                f_d = when(
                    below_x, lambda: pdf_extrapolate_linear(u_x, f_ad, f_bd), f_ad
                )
                finite = fabs(f_c) >= 1e-5
                f_c_safe = where(finite, f_c, 1.0)
                anom = where(finite, max((f_d - f_c) / f_c_safe / 0.01, -2.5), 1.0)
                return f_c * exp((anom * r + 1.0 - r) * log_r)

            def above():
                f_a = pdf_extrapolate_linear(u_q2, f_ac, f_ad)

                def both():
                    f_b = pdf_extrapolate_linear(u_q2, f_bc, f_bd)
                    return pdf_extrapolate_linear(u_x, f_a, f_b)

                return when(below_x, both, f_a)

            pdf.set(i, when(below_q2, below, when(above_q2, above, f_c)))

        loop(n, pid)

    when(~zero, extrapolate)


# The bicubic interpolation in log x and log Q^2 of the grid, and outside of it
# the extrapolation of pdf_outside_grid, which runs only for the points outside
# of the grid. The kernel is not vectorized, so both branch per point. The knots of the
# grid are padded by -inf and +inf, so that the segments of the n knots are 1 to n - 1,
# with the points below the grid in segment 0 and those above it in segment n, whose
# coefficients are zero.
@kernel
def interpolate_pdf(
    x: Float,
    q: Float,
    pid_indices: Int[n],
    grid_logx: SingleFloat[a],
    grid_logq2: SingleFloat[b],
    grid_coeffs: SingleFloat[16, c, d],
) -> {"pdf": Float[n]}:
    pdf = Output("pdf")
    logx, logq2 = log(x), log(q * q)
    x_index, logx_low, logx_high = binary_search(logx, grid_logx)
    q2_index, logq2_low, logq2_high = binary_search(logq2, grid_logq2)
    # (x and Q that are not positive or not a number fall below the grid)
    outside = (x_index == 0) | (q2_index == 0) | (q2_index == b.value() - 2)
    when(
        outside,
        lambda: pdf_outside_grid(
            x, q, pid_indices, grid_logx, grid_logq2, grid_coeffs, pdf
        ),
    )

    def within():
        t_logx = (logx - logx_low) / (logx_high - logx_low)
        t_logq2 = (logq2 - logq2_low) / (logq2_high - logq2_low)
        values = pdf_basis(t_logx, t_logq2)
        node = (a.value() - 1) * q2_index + x_index
        loop(
            n,
            lambda i: pdf.set(
                i, pdf_segment(grid_coeffs, pid_indices[i], node, values)
            ),
        )

    when(~outside, within)
    return WRITTEN


# The cubic interpolation in log Q^2 of the grid, and outside of it the
# extrapolation of AlphaS_Ipol of LHAPDF: below the first knot
# alpha_s(Q0^2) (Q^2 / Q0^2)^g with the logarithmic gradient g to the next
# knot of another Q, and above the last knot the last value, zero for Q that is
# not positive. The segment below the grid (0) holds alpha_s(Q0^2) and g as its
# first two coefficients, and the one above it the last value at both ends (see
# AlphaSGrid::initialize_coefficients).
@kernel
def interpolate_alpha_s(
    q: Float, grid_logq2: SingleFloat[b + 1], grid_coeffs: SingleFloat[4, b]
) -> {"alpha_s": Float}:
    logq2 = log(q * q)
    q2_index, logq2_low, logq2_high = binary_search(logq2, grid_logq2)

    # below the grid in a branch, so that the points within it take no
    # exponential (q that is not positive or not a number falls below the grid)
    def below_grid():
        below = grid_coeffs[0][0] * exp(grid_coeffs[1][0] * (logq2 - grid_logq2[1]))
        # (zero for q that is not positive, as in the padding of a batch, where
        # the power diverges)
        return where(q > 0.0, below, 0.0)

    def within_grid():
        t_logq2 = (logq2 - logq2_low) / (logq2_high - logq2_low)
        t_logq2_2 = t_logq2 * t_logq2
        t_logq2_3 = t_logq2_2 * t_logq2

        vl_val = 2 * t_logq2_3 - 3 * t_logq2_2 + 1
        vdl_val = t_logq2_3 - 2 * t_logq2_2 + t_logq2
        vh_val = -2 * t_logq2_3 + 3 * t_logq2_2
        vdh_val = t_logq2_3 - t_logq2_2
        values = [vl_val, vh_val, vdl_val, vdh_val]

        result = 0.0
        for j in range(4):
            result = result + values[j] * grid_coeffs[j][q2_index]
        return result

    below = q2_index == 0
    return when(below, below_grid, when(~below, within_grid, 0.0))
