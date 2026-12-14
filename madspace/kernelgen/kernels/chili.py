"""CHILI phase-space mapping, ported from the C++ kernels (formerly
src/kernels/chili.hpp)."""

from ..dsl import (
    EPS,
    PI,
    Dim,
    Float,
    SingleFloat,
    atan2,
    concat,
    cos,
    exp,
    fabs,
    kernel,
    log,
    max,
    min,
    scan,
    sin,
    sinh,
    sqrt,
    where,
)

n = Dim("n")


def pt_mapping(r_pt, pt2_min_i, pt2_max, pt_max, m_out_i):
    # with pt cut (without one, a finite pt2_min: the branch is not taken, but
    # 1 / 0 would make its zero gradient NaN)
    pt2_min_i = where(pt2_min_i > 1e-9, pt2_min_i, 1.0)
    pt2_withcut = 1.0 / (r_pt / pt2_max + (1.0 - r_pt) / pt2_min_i)
    pt_withcut = sqrt(pt2_withcut)
    det_pt_withcut = pt2_withcut * pt2_withcut * (1.0 / pt2_min_i - 1.0 / pt2_max)

    # without pt cut
    mm_pt_i = where(m_out_i > EPS, m_out_i, 1.0)
    pt_nocut = 2.0 * mm_pt_i * pt_max * r_pt / (2.0 * mm_pt_i + pt_max * (1.0 - r_pt))
    pt2_nocut = pt_nocut * pt_nocut
    factor_pt = 2.0 * mm_pt_i + pt_nocut
    denom_pt = mm_pt_i * (2.0 * mm_pt_i + pt_max)
    det_pt_nocut = pt_nocut * pt_max * factor_pt * factor_pt / denom_pt
    return (pt_withcut, pt2_withcut, det_pt_withcut), (pt_nocut, pt2_nocut,
            det_pt_nocut), mm_pt_i  # fmt: skip


def last_rapidity_range(e_sum, px_sum, py_sum, pz_sum, m_out_n, y_max_n, e_cm):
    mj2 = e_sum * e_sum - px_sum * px_sum - py_sum * py_sum - pz_sum * pz_sum
    yj = 0.5 * log((e_sum + pz_sum) / (e_sum - pz_sum))
    yj = where(e_sum < EPS, 99.0, yj)
    ptj2 = px_sum * px_sum + py_sum * py_sum
    m2 = m_out_n * m_out_n
    qt = sqrt(ptj2 + m2)
    mt = sqrt(ptj2 + max(mj2, 0.0))
    y_min_calc = -log(e_cm / qt * (1.0 - mt / e_cm * exp(-yj)))
    y_min_calc = max(y_min_calc, -y_max_n)  # apply potential cuts
    y_max_calc = log(e_cm / qt * (1.0 - mt / e_cm * exp(yj)))
    y_max_calc = min(y_max_calc, y_max_n)  # apply potential cuts
    dely = y_max_calc - y_min_calc
    return qt, y_min_calc, dely


def y_max_of(e_cm2, mt2, y_max_i):
    y_max_calc = log(sqrt(e_cm2 / 4.0 / mt2) + sqrt(e_cm2 / 4.0 / mt2 - 1.0))
    return min(y_max_i, y_max_calc)


@kernel
def chili_forward(
    r: Float[3 * n - 2],
    e_cm: Float,
    m_out: Float[n],
    pt_min: SingleFloat[n],
    y_max: SingleFloat[n],
) -> {"p_ext": Float[n + 2, 4], "det": Float}:
    # Handle the first n-1 outgoing t-channel particles
    e_cm2 = e_cm * e_cm
    pt_max = e_cm / 2.0  # loose bound; points with x1 or x2 >= 1 get zero weight
    pt2_max = pt_max * pt_max
    n_out = n.value()

    def step(i, e_sum, px_sum, py_sum, pz_sum, det_tmp):
        pt_min_i, y_max_i, m_out_i = pt_min[i], y_max[i], m_out[i]
        r_pt, r_y, r_phi = r[i], r[n_out - 1 + i], r[2 * n_out - 1 + i]

        # ---- get the pts
        pt2_min_i = pt_min_i * pt_min_i
        withcut, nocut, _ = pt_mapping(r_pt, pt2_min_i, pt2_max, pt_max, m_out_i)
        has_pt_cut = pt2_min_i > 1e-9
        pt, pt2, det_pt = (where(has_pt_cut, a, b) for a, b in zip(withcut, nocut))

        # ------ get first n-1 rapidities and phi
        mt2 = pt2 + m_out_i * m_out_i
        mt = sqrt(mt2)
        y_max_calc = y_max_of(e_cm2, mt2, y_max_i)
        y = y_max_calc * (2.0 * r_y - 1.0)
        phi = 2.0 * PI * r_phi + atan2(py_sum, px_sum)

        det_tmp = det_tmp / 4.0 * det_pt * 2.0 * y_max_calc * 2.0 * PI

        # calculate the momenta
        sinhy = sinh(y)
        coshy = sqrt(1.0 + sinhy * sinhy)
        e_i = mt * coshy
        px_i = pt * cos(phi)
        py_i = pt * sin(phi)
        pz_i = mt * sinhy
        sums = (e_sum + e_i, px_sum + px_i, py_sum + py_i, pz_sum + pz_i, det_tmp)
        return sums, [e_i, px_i, py_i, pz_i]

    (e_sum, px_sum, py_sum, pz_sum, det_tmp), p_t = scan(
        n - 1, step, (0.0, 0.0, 0.0, 0.0, 1.0)
    )

    # Build last t-channel momentum
    r_y, y_max_n, m_out_n = r[2 * n_out - 2], y_max[n_out - 1], m_out[n_out - 1]
    qt, y_min_calc, dely = last_rapidity_range(
        e_sum, px_sum, py_sum, pz_sum, m_out_n, y_max_n, e_cm
    )
    yn = y_min_calc + r_y * dely
    det_tmp = det_tmp * dely / e_cm2
    sinhyn = sinh(yn)
    coshyn = sqrt(1.0 + sinhyn * sinhyn)
    e_n = qt * coshyn
    pz_n = qt * sinhyn
    p_n = [e_n, -px_sum, -py_sum, pz_n]
    e_sum = e_sum + e_n
    pz_sum = pz_sum + pz_n

    # Build incoming momenta
    pp = e_sum + pz_sum
    pm = e_sum - pz_sum
    p_a = [pp / 2.0, 0.0, 0.0, pp / 2.0]
    p_b = [pm / 2.0, 0.0, 0.0, -pm / 2.0]

    # Get the bjorken variables
    x1 = pp / e_cm
    x2 = pm / e_cm

    # keep invalid point but set det/weight to zero (important to obtain correct
    # integral)
    det = where((x1 < 1.0) & (x2 < 1.0), det_tmp, 0.0)
    return concat(p_a, p_b, p_t, p_n), det


@kernel
def chili_inverse(
    p_ext: Float[n + 2, 4],
    e_cm: Float,
    m_out: Float[n],
    pt_min: SingleFloat[n],
    y_max: SingleFloat[n],
) -> {"r": Float[3 * n - 2], "det": Float}:
    # Handle the first n-1 outgoing particles
    # need same sums as in forward mapping
    e_cm2 = e_cm * e_cm
    pt_max = e_cm / 2.0
    pt2_max = pt_max * pt_max
    n_out = n.value()

    def step(i, e_sum, px_sum, py_sum, pz_sum, det_tmp):
        pt_min_i, y_max_i, m_out_i = pt_min[i], y_max[i], m_out[i]
        p_i = p_ext[i + 2]
        E, px, py, pz = p_i[0], p_i[1], p_i[2], p_i[3]

        # ---- invert pt mapping
        pt2 = px * px + py * py
        pt = sqrt(max(pt2, 0.0))
        pt2_min_i = pt_min_i * pt_min_i

        # with pt cut inversion:
        inv_pt2 = 1.0 / max(pt2, pt2_min_i)
        r_pt_cut = pt2_max * inv_pt2 * (pt2 - pt2_min_i) / (pt2_max - pt2_min_i)

        # no-cut inversion:
        mm_pt_i = where(m_out_i > EPS, m_out_i, 1.0)
        r_pt_nocut = pt * (2.0 * mm_pt_i + pt_max) / (pt_max * (2.0 * mm_pt_i + pt))

        has_pt_cut = pt2_min_i > 1e-9
        r_pt = where(has_pt_cut, r_pt_cut, r_pt_nocut)

        # get determinant
        withcut, nocut, _ = pt_mapping(r_pt, pt2_min_i, pt2_max, pt_max, m_out_i)
        det_pt = where(has_pt_cut, withcut[2], nocut[2])

        # ---- invert phi
        # forward: phi = 2 pi r_phi + atan2(py_sum, px_sum)
        phi = atan2(py, px)
        # i == 0
        phi_first = where(phi < 0.0, phi + 2.0 * PI, phi)
        r_phi_first = phi_first / (2.0 * PI)
        # for i>0, need to subtract previous sums
        base = atan2(py_sum, px_sum)
        r_phi = (phi - base) / (2.0 * PI)
        r_phi = where(r_phi < 0.0, r_phi + 1.0, r_phi)
        r_phi = where(r_phi >= 1.0, r_phi - 1.0, r_phi)
        r_phi = where(i == 0, r_phi_first, r_phi)

        # ---- compute y from momentum (same rapidity used forward), from
        # E + |pz| = m_T e^|y| with the given mass, as E - |pz| cancels for a
        # particle along the beam
        mt2 = pt2 + m_out_i * m_out_i
        mt = sqrt(mt2)
        y_abs = log((E + fabs(pz)) / mt)
        y = where(pz < 0.0, -y_abs, y_abs)
        y_max_calc = y_max_of(e_cm2, mt2, y_max_i)

        # invert y = y_max_calc * (2 r_y - 1)
        r_y = (y / y_max_calc + 1.0) * 0.5

        det_tmp = det_tmp * 4.0 / (det_pt * (2.0 * y_max_calc) * (2.0 * PI))

        # update sums (must match forward)
        sums = (e_sum + E, px_sum + px, py_sum + py, pz_sum + pz, det_tmp)
        return sums, [r_pt, r_y, r_phi]

    (e_sum, px_sum, py_sum, pz_sum, det_tmp), r_t = scan(
        n - 1, step, (0.0, 0.0, 0.0, 0.0, 1.0)
    )

    # -------------------------------------------------------------------------
    # Invert last outgoing momentum p_ext[n_out+1]
    p_n = p_ext[n_out + 1]
    E_n = p_n[0]
    pz_n = p_n[3]

    qt, y_min_calc, dely = last_rapidity_range(
        e_sum, px_sum, py_sum, pz_sum, m_out[n_out - 1], y_max[n_out - 1], e_cm
    )
    det_tmp = det_tmp * (e_cm2 / dely)

    # invert yn from last momentum, with its transverse mass qt as above
    yn_abs = log((E_n + fabs(pz_n)) / qt)
    yn = where(pz_n < 0.0, -yn_abs, yn_abs)
    r_y = (yn - y_min_calc) / dely

    r = concat(r_t.part(0), r_t.part(1), r_y, r_t.part(2))
    return r, det_tmp
