#pragma once

#include "../kinematics.hpp"
#include "common.hpp"

namespace madspace {
namespace kernels {

// The MC counterterms of MC@NLO (arXiv:hep-ph/0204244) as MadFKS computes
// them for one FKS history in compute_MCsubtraction_kl of montecarlocounter.f
// (MadGraph), for the QCD splittings and the showers PYTHIA8 and HERWIG7. The
// kernels are scalar (one event at a time) and port the branches of the
// Fortran one by one: the invariants of prepare_mc_kinematics, the G
// functions of compute_gfun, the shower variables zPY8, xiPY8, xjacPY8,
// zHW7, xiHW7, xjacHW7, the scale qMC of get_qMC, the dead zones of
// get_dead_zone, the splitting kernels of compute_splitting_kernels and the
// damping of compute_damping_weight. The momenta can be in any frame: the
// energies and momenta of the partonic center-of-mass frame that the kernels
// take come from invariants.

// Values of the first entry of the options of mcatnlo_mc_counterterm.
constexpr int MCATNLO_PYTHIA8 = 0;
constexpr int MCATNLO_HERWIG7 = 1;

// tiny of the module mc_counterterms, the threshold of the expansions of the
// shower variables at the soft and collinear endpoints
constexpr double MCATNLO_ENDPOINT = 1e-5;
// tiny of classify_mc_kernel_limits
constexpr double MCATNLO_LIMIT = 1e-6;

// The state of the active history of mc_counterterms: ileg (1 and 2 an
// incoming emitter on the left and on the right, 3 a massive outgoing one, 4
// a massless outgoing one), s = shat_n1 and the invariants of
// prepare_mc_kinematics.
template <typename T>
struct MCatNLOKinematics {
    int ileg, shower;
    FVal<T> s, xi, y, x, yij, xm12, xm22, xtk, xuk, xq1q, xq2q, w1, w2, xij, betad,
        betas, kn, knbar, kn0;
};

// emscafun: 0 below 0, 1 above 1 and x^2a / (x^2a + (1 - x)^2a) between
template <typename T>
KERNELSPEC FVal<T> mcatnlo_emscafun(FVal<T> x, FVal<T> alpha) {
    if (x <= 0.) {
        return 0.;
    }
    if (x >= 1.) {
        return 1.;
    }
    FVal<T> a = pow(x, 2. * alpha);
    return a / (a + pow(1. - x, 2. * alpha));
}

// gfunction: goes smoothly to zero as |w| goes to 1, one for alpha <= 0
template <typename T>
KERNELSPEC FVal<T>
mcatnlo_gfunction(FVal<T> w, FVal<T> alpha, FVal<T> beta, FVal<T> delta) {
    constexpr double tiny = 1e-5, cutoff = 1., cutoff2 = 0.99;
    if (!(alpha > 0.)) {
        return 1.;
    }
    FVal<T> wmin = beta < 0. ? FVal<T>(0.) : max(FVal<T>(0.), FVal<T>(1. - delta));
    FVal<T> wg = min(FVal<T>(1. - (1. - wmin) * fabs(beta)), FVal<T>(cutoff - tiny));
    FVal<T> aw = fabs(w);
    if (aw > wg && aw < cutoff2) {
        FVal<T> tt = (aw - wg) / (cutoff - wg);
        FVal<T> a = pow(1. - tt, 2. * alpha);
        return a / (pow(tt, 2. * alpha) + a);
    }
    if (aw >= cutoff2) {
        return 0.;
    }
    return 1.;
}

// get_zeta of montecarlocounter.f
template <typename T>
KERNELSPEC FVal<T>
mcatnlo_zeta(FVal<T> xs, FVal<T> xw1, FVal<T> xw2, FVal<T> xxm12, FVal<T> xxm22) {
    FVal<T> eps = 1. - (xxm12 - xxm22) / (xs - xw1);
    FVal<T> beta = sqrt(eps * eps - 4. * xs * xxm22 / ((xs - xw1) * (xs - xw1)));
    return ((2. * xs - (xs - xw1) * eps) * xw2 +
            (xs - xw1) * ((xw1 + xw2) * beta - eps * xw1)) /
        ((xs - xw1) * beta * (2. * xs - (xs - xw1) * eps + (xs - xw1) * beta));
}

// py8_massive_fsr_fractions: z and 1 - z of PYTHIA8 for a massive emitter,
// the massive daughter rescaling undone with the real radiator
template <typename T>
KERNELSPEC Pair<FVal<T>, FVal<T>>
mcatnlo_py8_massive_fractions(const MCatNLOKinematics<T>& k, FVal<T> xi, FVal<T> y) {
    FVal<T> eminus = k.xm12 / (k.kn0 + k.kn);
    FVal<T> gap = eminus + (1. - y) * k.kn;
    FVal<T> emitted = sqrt(k.s) * xi / 2.;
    FVal<T> z = (eminus * eminus + 2. * k.kn0 * k.kn * (1. - y)) /
        (2. * gap * (k.kn0 + emitted));
    FVal<T> omz = (k.xm12 / (2. * gap) + emitted) / (k.kn0 + emitted);
    return {z, omz};
}

// The invariants of prepare_mc_kinematics (fill_invariants_ileg1 to 4) and
// x, yij, betad, betas, from the momenta of the real process p (two incoming
// first), its FKS variables xi and y, the positions i and j of i_fks and
// j_fks, the mass jmass of j and the momentum of the mother in the Born
// p_mother. kn and kn0 are the momentum and energy of j and knbar that of the
// mother in the partonic center-of-mass frames of the real process and of
// the Born.
template <typename T>
KERNELSPEC MCatNLOKinematics<T> mcatnlo_kinematics(
    FIn<T, 2> p,
    FourMom<T> p_mother,
    FourMom<T> q_born,
    FVal<T> xi,
    FVal<T> y,
    std::size_t i,
    std::size_t j,
    FVal<T> jmass,
    int shower
) {
    MCatNLOKinematics<T> k{};
    k.shower = shower;
    k.ileg = j == 0 ? 1 : j == 1 ? 2 : jmass != 0. ? 3 : 4;
    auto p1 = load_mom<T>(p[0]), p2 = load_mom<T>(p[1]);
    auto p_i = load_mom<T>(p[i]), p_j = load_mom<T>(p[j]);
    FourMom<T> q, rec;
    for (int mu = 0; mu < 4; ++mu) {
        q[mu] = p1[mu] + p2[mu];
        rec[mu] = q[mu] - p_i[mu] - p_j[mu];
    }
    k.s = lsquare<T>(q);
    k.xi = xi;
    k.y = y;
    FVal<T> rs = sqrt(k.s);
    k.kn0 = ldot<T>(p_j, q) / rs;
    k.kn = sqrt(max(FVal<T>(0.), FVal<T>(k.kn0 * k.kn0 - lsquare<T>(p_j))));
    FVal<T> mother_energy = ldot<T>(p_mother, q_born) / sqrt(lsquare<T>(q_born));
    k.knbar = sqrt(
        max(FVal<T>(0.), FVal<T>(mother_energy * mother_energy - lsquare<T>(p_mother)))
    );
    if (k.ileg == 1) {
        k.xtk = -k.s * xi * (1. - y) / 2.;
        k.xuk = -k.s * xi * (1. + y) / 2.;
    } else if (k.ileg == 2) {
        k.xtk = -k.s * xi * (1. + y) / 2.;
        k.xuk = -k.s * xi * (1. - y) / 2.;
    } else if (k.ileg == 3) {
        // xk1 = p_j, xk2 = the recoil
        k.xm12 = jmass * jmass;
        k.xm22 = lsquare<T>(rec);
        k.xtk = -2. * ldot<T>(p1, p_i);
        k.xuk = -2. * ldot<T>(p2, p_i);
        k.xq1q = -2. * ldot<T>(p1, p_j) + k.xm12;
        k.xq2q = -2. * ldot<T>(p2, rec) + k.xm22;
        k.w1 = -k.xq1q + k.xq2q - k.xtk;
        k.w2 = -k.xq2q + k.xq1q - k.xuk;
    } else {
        // xk1 = the recoil, xk2 = p_j
        k.xm12 = lsquare<T>(rec);
        k.xtk = -2. * ldot<T>(p1, p_i);
        k.xuk = -2. * ldot<T>(p2, p_i);
        k.xij = 2. * (1. - k.xm12 / k.s - xi) / (2. - xi * (1. - y));
        k.w2 = k.s * xi * k.xij * (1. - y) / 2.;
        k.xq2q = -k.s * k.xij * (2. - ldot<T>(p1, p_j) * 4. / (k.s * k.xij)) / 2.;
        k.xq1q = k.xuk + k.xq2q + k.w2;
        k.w1 = -k.xq1q + k.xq2q - k.xtk;
    }
    k.x = 1. - xi;
    k.yij = y;
    FVal<T> d = 1. - (k.xm12 - k.xm22) / k.s;
    k.betad = sqrt(d * d - 4. * k.xm22 / k.s);
    k.betas = 1. + (k.xm12 - k.xm22) / k.s;
    return k;
}

// The relative transverse momentum qMC of the splitting (get_qMC)
template <typename T>
KERNELSPEC FVal<T> mcatnlo_q_mc(const MCatNLOKinematics<T>& k) {
    FVal<T> xi = k.xi, y = k.y;
    if (k.shower == MCATNLO_PYTHIA8) {
        if (k.ileg == 1) {
            return sqrt(-k.xtk * xi);
        }
        if (k.ileg == 2) {
            return sqrt(-k.xuk * xi);
        }
        if (k.ileg == 3) {
            auto [z, omz] = mcatnlo_py8_massive_fractions<T>(k, xi, y);
            FVal<T> gap = k.xm12 / (k.kn0 + k.kn) + (1. - y) * k.kn;
            return sqrt(z * omz * sqrt(k.s) * xi * gap);
        }
        FVal<T> omz = k.s * xi / (k.s + k.w2 - k.xm12);
        return sqrt((1. - omz) * omz * k.w2);
    }
    if (k.ileg <= 2) {
        return xi / 2. * sqrt(k.s * (1. - y * y));
    }
    FVal<T> arg;
    if (k.ileg == 3) {
        FVal<T> zeta1 = mcatnlo_zeta<T>(k.s, k.w1, k.w2, k.xm12, k.xm22);
        arg = zeta1 * ((1. - zeta1) * k.w1 - zeta1 * k.xm12);
    } else {
        FVal<T> zeta2 = mcatnlo_zeta<T>(k.s, k.w2, k.w1, k.xm22, k.xm12);
        arg = zeta2 * (1. - zeta2) * k.w2;
    }
    // MadFKS stops below -tiny
    return sqrt(max(FVal<T>(0.), arg));
}

// The shower variables z, xi and the Jacobian d(z, xi) / d(x, y) of zPY8,
// xiPY8, xjacPY8 and zHW7, xiHW7, xjacHW7, z and xi -1 and the Jacobian 0
// outside of the shower phase space. HERWIG7 with a massive emitter (ileg 3)
// is not ported, since MadFKS stops there for quarks and leptons.
template <typename T>
KERNELSPEC Triplet<FVal<T>, FVal<T>, FVal<T>>
mcatnlo_shower_variables(const MCatNLOKinematics<T>& k) {
    constexpr double tiny = MCATNLO_ENDPOINT;
    FVal<T> s = k.s, x = k.x, yij = k.yij, xm12 = k.xm12, w1 = k.w1, w2 = k.w2;
    FVal<T> z = -1., xi = -1., jac = 0.;
    // derivatives of w1 and w2 with respect to x and y for ileg 4
    // (dinvariants_dFKS)
    FVal<T> den = (1. + yij + x * (1. - yij)) * (1. + yij + x * (1. - yij));
    FVal<T> dw1dx = -2. * (s * (1. + yij) + xm12 * (1. - yij)) / den;
    FVal<T> dw2dx = (1. - yij) *
        (s * (1. + yij - x * (2. * (1. + yij) + x * (1. - yij))) + 2. * xm12) / den;
    FVal<T> dw1dy = (1. - x) * 2. * (s * x - xm12) / den;
    FVal<T> dw2dy = -2. * (1. - x) * (s * x - xm12) / den;
    if (k.shower == MCATNLO_PYTHIA8) {
        FVal<T> omz3 = 0.;
        if (k.ileg <= 2) {
            z = x;
        } else if (k.ileg == 3) {
            auto [z3, omz] = mcatnlo_py8_massive_fractions<T>(k, 1. - x, yij);
            z = z3;
            omz3 = omz;
        } else if (1. - x < tiny) {
            z = 1. - s * (1. - x) / (s - xm12);
        } else if (1. - yij < tiny) {
            z = (s * x - xm12) / (s - xm12) +
                (1. - yij) * (1. - x) * (1. - x) * s * (s * x - xm12) /
                    (2. * (s - xm12) * (s - xm12));
        } else {
            z = 1. - s * (1. - x) / (s + w2 - xm12);
        }
        if (z < 0. || z > 1.) {
            return {-1., -1., 0.};
        }
        FVal<T> tmp;
        if (k.ileg <= 2) {
            xi = s * (1. - x) * (1. - x) * (1. - yij) / 2.;
            tmp = -s * (1. - x) * (1. - x) / 2.;
        } else if (k.ileg == 3) {
            FVal<T> gap = xm12 / (k.kn0 + k.kn) + (1. - yij) * k.kn;
            xi = z * omz3 * sqrt(s) * (1. - x) * gap;
            FVal<T> geometry = (1. + x) * k.kn + (1. - x) * yij * k.kn0;
            tmp = 2. * sqrt(s) * k.kn * k.kn / geometry * z * omz3 * omz3;
        } else {
            if (1. - x < tiny) {
                xi = s * (1. - x) * (1. - x) * (1. - yij) / 2.;
            } else if (1. - yij < tiny) {
                xi = s * (1. - x) * (1. - x) * (1. - yij) * (s * x - xm12) *
                    (s * x - xm12) / (2. * (s - xm12) * (s - xm12));
            } else {
                xi = z * (1. - z) * w2;
            }
            // xjacPY8 takes 1 - yij <= tiny where xiPY8 takes 1 - yij < tiny
            if (1. - x < tiny) {
                tmp = s * s * (1. - x) * (1. - x) / (2. * (s - xm12));
            } else if (1. - yij <= tiny) {
                FVal<T> d = 2. * (s - xm12);
                tmp = 4. * s * s * (1. - x) * (1. - x) * (s * x - xm12) *
                    (s * x - xm12) / (d * d * d);
            } else {
                tmp = s / (s + w2 - xm12) * dw2dy * z * (1. - z);
            }
        }
        if (xi < 0.) {
            xi = -1.;
        }
        return {z, xi, fabs(tmp)};
    }
    if (k.ileg == 3) {
        return {-1., -1., 0.};
    }
    if (k.ileg <= 2) {
        z = 1. - (1. - x) * (1. + yij) / 2.;
    } else if (1. - x < tiny) {
        z = 1. - (1. - x) * (1. + yij) * s / (2. * (s - xm12));
    } else if (1. - yij < tiny) {
        z = (s * x - xm12) / (s - xm12) +
            (1. - yij) * (1. - x) * s * (s * x + xm12 * (x - 2.)) * (s * x - xm12) /
                (2. * (s - xm12) * (s - xm12) * (s - xm12));
    } else {
        z = 1. - mcatnlo_zeta<T>(s, w2, w1, k.xm22, xm12);
    }
    if (z < 0. || z > 1.) {
        return {-1., -1., 0.};
    }
    FVal<T> tmp;
    if (k.ileg <= 2) {
        xi = s * (1. - yij) / (1. + yij);
        tmp = -s / (1. + yij);
    } else if (1. - x < tiny) {
        xi = (1. - yij) * (s - xm12) * (s - xm12) / (s * (1. + yij));
        tmp = -(s - xm12) / (1. + yij);
    } else if (1. - yij < tiny) {
        xi = (1. - yij) * (s - xm12) * (s - xm12) / (2. * s);
        tmp = -(s - xm12) / 2.;
    } else {
        xi = w2 / (z * (1. - z));
        FVal<T> eps = 1. + xm12 / (s - w2);
        FVal<T> beta = sqrt(eps * eps - 4. * s * xm12 / ((s - w2) * (s - w2)));
        tmp = -(dw1dy * dw2dx - dw1dx * dw2dy) / (z * (1. - z)) / ((s - w2) * beta);
    }
    if (xi < 0.) {
        xi = -1.;
    }
    return {z, xi, fabs(tmp)};
}

// py8_global_fsr_support without the photon conversion: the z boundaries of
// SimpleTimeShower::pT2nextQCD (PYTHIA 8.318) with the dipole and recoil
// masses of the complete hard final state
template <typename T>
KERNELSPEC bool mcatnlo_py8_fsr_support(
    FVal<T> z, FVal<T> pt2, FVal<T> s, FVal<T> mrad2, FVal<T> mrec2, FVal<T> mpair2
) {
    constexpr double epsilon = 2.220446049250313e-16;
    if (s <= 0. || mrad2 < 0. || mpair2 < 0. || pt2 < 0. || z < 0. || z > 1.) {
        return false;
    }
    if (mrec2 < -64. * epsilon * s) {
        return false;
    }
    FVal<T> mrec2_safe = max(FVal<T>(0.), mrec2);
    if (mrec2_safe >= s) {
        return false;
    }
    FVal<T> rs = sqrt(s) - sqrt(mrec2_safe);
    FVal<T> mdip2 = rs * rs - mrad2;
    if (mdip2 <= 0.) {
        return false;
    }
    FVal<T> zprod = z * (1. - z);
    if (pt2 > zprod * mdip2) {
        return false;
    }
    FVal<T> sum = s + mpair2 - mrec2_safe;
    return !(mpair2 * s > zprod * sum * sum);
}

// get_dead_zone for a QCD splitting: whether the splitting with the shower
// variables z and xi and the scale q_mc is inside the shower phase space of
// the connection of the mother to the partner (e0sq the product of their
// Born momenta, q2 the square of their sum, xmp2 the squared mass of the
// partner, final whether the partner is outgoing), below max_scale
template <typename T>
KERNELSPEC bool mcatnlo_in_zone(
    const MCatNLOKinematics<T>& k,
    FVal<T> z,
    FVal<T> xi,
    FVal<T> q_mc,
    FVal<T> e0sq,
    FVal<T> q2,
    FVal<T> xmp2,
    bool final_partner,
    FVal<T> max_scale
) {
    if (z < 0. || xi < 0.) {
        return false;
    }
    bool zone = true;
    FVal<T> xmm2 = 0., ww = k.w2, xmr2 = k.xm12;
    if (k.ileg == 3) {
        xmm2 = k.xm12;
        ww = k.w1;
        xmr2 = k.xm22;
    }
    if (k.ileg > 2 && k.shower == MCATNLO_PYTHIA8) {
        if (!mcatnlo_py8_fsr_support<T>(z, xi, k.s, xmm2, xmr2, xmm2 + ww)) {
            return false;
        }
        xmr2 = max(FVal<T>(0.), xmr2);
        FVal<T> a = sqrt(xmp2 + xmm2 + 2. * e0sq) - sqrt(xmp2);
        FVal<T> mdip = sqrt(max(FVal<T>(0.), FVal<T>(a * a - xmm2)));
        FVal<T> b = sqrt(k.s) - sqrt(xmr2);
        FVal<T> mdip_g = sqrt(b * b - xmm2);
        max_scale = min(max_scale, min(FVal<T>(mdip / 2.), FVal<T>(mdip_g / 2.)));
    }
    if (k.shower == MCATNLO_HERWIG7) {
        FVal<T> upscale2 = 2. * e0sq;
        if (k.ileg > 2) {
            upscale2 = 2. * e0sq + xmm2;
            if (final_partner) {
                FVal<T> c = q2 + xmm2 - xmp2;
                FVal<T> lambda = sqrt(c * c - 4. * q2 * xmm2);
                upscale2 = (c + lambda) / 2.;
            }
        }
        zone = xi < upscale2;
    } else if (k.ileg <= 2) {
        FVal<T> r = xi / z / k.s;
        if (z > 1. - sqrt(r) * (sqrt(1. + r / 4.) - sqrt(r / 4.))) {
            zone = false;
        }
    }
    if (q_mc > max_scale) {
        zone = false;
    }
    return zone;
}

// AP_reduced of fks_singular.f, its QCD entry with g = 1 and t = 1: (1 - z)
// times the Altarelli-Parisi kernel of the splitting into the particles 1
// and 2 of colors col1 and col2 (8 or +-3), z the fraction of 1
template <typename T>
KERNELSPEC FVal<T> mcatnlo_ap(int col1, int col2, FVal<T> z) {
    if (col1 == 8 && col2 == 8) {
        return 2. * QCD_CA * ((1. - z) * (1. - z) / z + z + z * (1. - z) * (1. - z));
    }
    if (col1 != 8 && col2 != 8) {
        return QCD_TR * (z * z + (1. - z) * (1. - z)) * (1. - z);
    }
    if (col2 == 8) {
        return QCD_CF * (1. + z * z);
    }
    return QCD_CF * (1. + (1. - z) * (1. - z)) * (1. - z) / z;
}

// Qterms_reduced_timelike (final) and Qterms_reduced_spacelike (initial),
// their QCD entries with g = 1 and t = 1
template <typename T>
KERNELSPEC FVal<T> mcatnlo_q_terms(int col1, int col2, FVal<T> z, bool final_state) {
    if (final_state) {
        if (col1 == 8 && col2 == 8) {
            return -4. * QCD_CA * z * (1. - z) * (1. - z);
        }
        if (col1 != 8 && col2 != 8) {
            return 4. * QCD_TR * z * (1. - z) * (1. - z);
        }
        return 0.;
    }
    if (col1 == 8 && col2 == 8) {
        return -4. * QCD_CA * (1. - z) * (1. - z) / z;
    }
    if (col1 == 8 && col2 != 8) {
        return -4. * QCD_CF * (1. - z) * (1. - z) / z;
    }
    return 0.;
}

// AP_reduced_SUSY, its QCD entry: a gluino (col1 8) or a squark emits a
// gluon
template <typename T>
KERNELSPEC FVal<T> mcatnlo_ap_susy(int col1, FVal<T> z) {
    if (col1 == 8) {
        return QCD_CA * (1. + z * z);
    }
    return 2. * QCD_CF * z;
}

// py8_gluon_recoil_weight (SimpleTimeShower::pT2nextQCD of PYTHIA 8.318)
template <typename T>
KERNELSPEC FVal<T>
mcatnlo_py8_gluon_recoil_weight(FVal<T> z, FVal<T> s, FVal<T> mrec2, FVal<T> mpair2) {
    constexpr double xmargin = 1e-12;
    if (mrec2 <= 0.) {
        return 1.;
    }
    FVal<T> r = mrec2 / s, v = mpair2 / s;
    FVal<T> d1 = (1. - r) * z - v * (1. - z);
    FVal<T> d2 = (1. - r) * (1. - z) - v * z;
    return max(
        FVal<T>(0.),
        FVal<T>(
            1. -
            r * max(FVal<T>(xmargin), v) /
                (max(FVal<T>(xmargin), d1) * max(FVal<T>(xmargin), d2))
        )
    );
}

// compute_splitting_kernels for a QCD splitting with g = 1: the kernel and
// its azimuthal part (xkern(1), xkernazi(1)), from the colors of i, j and the
// mother and the PDG code of j, the shower variables z, xi and their Jacobian
// and the classification of classify_mc_kernel_limits
template <typename T>
KERNELSPEC Pair<FVal<T>, FVal<T>> mcatnlo_splitting_kernels(
    const MCatNLOKinematics<T>& k,
    int i_type,
    int j_type,
    int m_type,
    int j_pdg,
    FVal<T> z,
    FVal<T> xi,
    FVal<T> jac,
    bool collinear,
    bool nonsoft
) {
    FVal<T> s = k.s, x = k.x, yij = k.yij, xm12 = k.xm12;
    // xfact_ileg12, xfact_ileg3 and xfact_ileg4 without 1 / N_p
    FVal<T> xfact12 = (1. - yij) * (1. - x) / x * 4. / s;
    FVal<T> geometry = (1. + x) * k.kn + (1. - x) * yij * k.kn0;
    FVal<T> xfact3 =
        fabs(geometry) / (k.kn * k.kn) * k.knbar * (1. - x) * (1. - yij) * 2. / s;
    FVal<T> xfact4 = (2. - (1. - x) * (1. - yij)) / k.xij * (1. - xm12 / s) * (1. - x) *
        (1. - yij) * 2. / s;
    bool initial = k.ileg <= 2;
    int emitter = initial ? j_type : m_type;
    // the particles of AP_reduced: the mother and i for an incoming emitter, j
    // and i for an outgoing one
    int col1 = initial ? m_type : j_type;
    FVal<T> xkern = 0., xkernazi = 0.;
    bool jacobian = false;
    double n_p = 1.;
    FVal<T> sxm = s - xm12, sx = s * x - xm12;
    if (emitter == 8 && i_type == 8) {
        // g -> g g, go -> go g (icode 1)
        n_p = 2.;
        if (k.ileg <= 2) {
            if (collinear) {
                FVal<T> a = 1. - x * (1. - x);
                xkern = (1. / n_p) * 8. * QCD_CA * a * a / (s * x * x);
                xkernazi =
                    -(1. / n_p) * 16. * QCD_CA * (1. - x) * (1. - x) / (s * x * x);
            } else if (nonsoft) {
                jacobian = true;
                xkern =
                    xfact12 / n_p * mcatnlo_ap<T>(col1, i_type, z) / (xi * (1. - z));
                xkernazi = xfact12 / n_p * mcatnlo_q_terms<T>(col1, i_type, z, false) /
                    (xi * (1. - z));
            }
        } else if (k.ileg == 3) {
            if (nonsoft) {
                jacobian = true;
                FVal<T> ap = mcatnlo_ap_susy<T>(j_type, z);
                // PYTHIA8 gives each gluino color end C_F
                if (k.shower == MCATNLO_PYTHIA8 &&
                    (j_pdg == 1000021 || j_pdg == -1000021)) {
                    ap = ap * n_p * QCD_CF / QCD_CA;
                }
                xkern = xfact3 / n_p * ap / (xi * (1. - z));
            }
        } else if (collinear) {
            FVal<T> a = s * s * (1. - (1. - x) * x) - s * (1. + x) * xm12 + xm12 * xm12;
            xkern = (1. / n_p) * (8. * QCD_CA * a * a) / (s * sxm * sxm * sx * sx);
            xkernazi =
                -(1. / n_p) * (16. * QCD_CA * s * (1. - x) * (1. - x)) / (sxm * sxm);
        } else if (nonsoft) {
            jacobian = true;
            xkern = xfact4 / n_p * mcatnlo_ap<T>(j_type, i_type, z) / (xi * (1. - z));
            xkernazi = xfact4 / n_p * mcatnlo_q_terms<T>(j_type, i_type, z, true) /
                (xi * (1. - z));
        }
    } else if (emitter == 8) {
        // g -> q q~ (icode 2)
        if (k.ileg <= 2) {
            n_p = 1.;
            if (collinear) {
                xkern = (1. / n_p) * 4. * QCD_TR * (1. - x) *
                    ((1. - x) * (1. - x) + x * x) / (s * x);
            } else if (nonsoft) {
                jacobian = true;
                xkern =
                    xfact12 / n_p * mcatnlo_ap<T>(col1, i_type, z) / (xi * (1. - z));
            }
        } else if (k.ileg == 4) {
            n_p = 2.;
            if (collinear) {
                FVal<T> a =
                    s * s * (1. - 2. * (1. - x) * x) - 2. * s * x * xm12 + xm12 * xm12;
                xkern = (1. / n_p) * (4. * QCD_TR * (1. - x) * a) / (sxm * sxm * sx);
                xkernazi =
                    (1. / n_p) * (16. * QCD_TR * s * (1. - x) * (1. - x)) / (sxm * sxm);
            } else if (nonsoft) {
                jacobian = true;
                xkern =
                    xfact4 / n_p * mcatnlo_ap<T>(j_type, i_type, z) / (xi * (1. - z));
                xkernazi = xfact4 / n_p * mcatnlo_q_terms<T>(j_type, i_type, z, true) /
                    (xi * (1. - z));
            }
        }
    } else if (i_type != 8) {
        // q -> g q (icode 3)
        if (k.ileg <= 2) {
            n_p = 2.;
            if (collinear) {
                xkern = (1. / n_p) * 4. * QCD_CF * (1. - x) *
                    ((1. - x) * (1. - x) + 1.) / (s * x * x);
                xkernazi =
                    -(1. / n_p) * 16. * QCD_CF * (1. - x) * (1. - x) / (s * x * x);
            } else if (nonsoft) {
                jacobian = true;
                xkern =
                    xfact12 / n_p * mcatnlo_ap<T>(col1, i_type, z) / (xi * (1. - z));
                xkernazi = xfact12 / n_p * mcatnlo_q_terms<T>(col1, i_type, z, false) /
                    (xi * (1. - z));
            }
        } else if (k.ileg == 3) {
            if (nonsoft) {
                jacobian = true;
                xkern = xfact3 * mcatnlo_ap<T>(j_type, i_type, z) / (xi * (1. - z));
            }
        } else if (collinear) {
            xkern =
                (4. * QCD_CF * (1. - x) * (s * s * (1. - x) * (1. - x) + sxm * sxm)) /
                (sxm * sx * sx);
        } else if (nonsoft) {
            jacobian = true;
            xkern = xfact4 * mcatnlo_ap<T>(j_type, i_type, z) / (xi * (1. - z));
        }
    } else {
        // q -> q g, sq -> sq g (icode 4)
        if (k.ileg <= 2) {
            if (collinear) {
                xkern = 4. * QCD_CF * (1. + x * x) / (s * x);
            } else if (nonsoft) {
                jacobian = true;
                xkern = xfact12 * mcatnlo_ap<T>(col1, i_type, z) / (xi * (1. - z));
            }
        } else if (k.ileg == 3) {
            if (nonsoft) {
                jacobian = true;
                int a = j_pdg < 0 ? -j_pdg : j_pdg;
                bool sm = a <= 6 || a == 11 || a == 13 || a == 15;
                // PYTHIA8 takes 1 + z^2 for any emitter, HERWIG7 the massive
                // kernel of AP_reduced_massive for the quarks and leptons,
                // which MadFKS does not provide (not ported)
                FVal<T> ap = k.shower == MCATNLO_PYTHIA8 || sm
                    ? mcatnlo_ap<T>(j_type, i_type, z)
                    : mcatnlo_ap_susy<T>(j_type, z);
                xkern = xfact3 * ap / (xi * (1. - z));
            }
        } else if (collinear) {
            xkern = 4. * QCD_CF *
                (s * s * (1. + x * x) - 2. * xm12 * (s * (1. + x) - xm12)) /
                (s * sxm * sx);
        } else if (nonsoft) {
            jacobian = true;
            xkern = xfact4 * mcatnlo_ap<T>(j_type, i_type, z) / (xi * (1. - z));
        }
    }
    if (jacobian) {
        xkern = xkern * jac;
        xkernazi = xkernazi * jac;
    }
    if (k.shower == MCATNLO_PYTHIA8 && k.ileg == 4 && !collinear && m_type == 8 &&
        i_type == 8 && j_type == 8) {
        xkern = xkern * mcatnlo_py8_gluon_recoil_weight<T>(z, s, xm12, k.w2);
    }
    return {xkern, xkernazi};
}

// The Born of the MC counterterms of get_mbar in montecarlocounter.f.

// sqrt(p_0 + p_3) of the massless spinors of IXXXXX and OXXXXX (ALOHA), from
// the light-cone identity for p_3 < 0
template <typename T>
KERNELSPEC FVal<T> mcatnlo_spinor_root(FourMom<T> p) {
    if (p[3] < 0. && (p[1] != 0. || p[2] != 0.)) {
        return sqrt((p[1] * p[1] + p[2] * p[2]) / (fabs(p[0]) - p[3]));
    }
    if (p[1] == 0. && p[2] == 0. && p[3] < 0.) {
        return 0.;
    }
    return sqrt(max(FVal<T>(0.), FVal<T>(p[0] + p[3])));
}

// The phase <ij>/[ij] of mc_born_azimuth_phase from the massless spinors of
// p_i (IXXXXX) and p_j (OXXXXX), as its real and imaginary part
template <typename T>
KERNELSPEC Pair<FVal<T>, FVal<T>> mcatnlo_azimuth_phase(FourMom<T> pi, FourMom<T> pj) {
    FVal<T> si = mcatnlo_spinor_root<T>(pi), sj = mcatnlo_spinor_root<T>(pj);
    // IXXXXX(p_i, +1) = (0, 0, a1, a2), IXXXXX(p_i, -1) = (c2, c1, 0, 0),
    // OXXXXX(p_j, -1) = (0, 0, b2, b1), OXXXXX(p_j, +1) = (d1, d2, 0, 0)
    FVal<T> a1 = si, a2r, a2i, c1 = si, c2r, c2i;
    if (si != 0.) {
        a2r = pi[1] / si;
        a2i = pi[2] / si;
        c2r = -pi[1] / si;
        c2i = pi[2] / si;
    } else {
        a2r = -sqrt(2. * pi[0]);
        a2i = 0.;
        c2r = sqrt(2. * pi[0]);
        c2i = 0.;
    }
    FVal<T> b1 = sj, b2r, b2i, d1 = sj, d2r, d2i;
    if (sj != 0.) {
        b2r = -pj[1] / sj;
        b2i = -pj[2] / sj;
        d2r = pj[1] / sj;
        d2i = -pj[2] / sj;
    } else {
        b2r = sqrt(2. * pj[0]);
        b2i = 0.;
        d2r = -sqrt(2. * pj[0]);
        d2i = 0.;
    }
    FVal<T> angle_r = a1 * b2r + a2r * b1, angle_i = a1 * b2i + a2i * b1;
    FVal<T> recta_r = c2r * d1 + c1 * d2r, recta_i = c2i * d1 + c1 * d2i;
    FVal<T> norm = recta_r * recta_r + recta_i * recta_i;
    return {
        (angle_r * recta_r + angle_i * recta_i) / norm,
        (angle_i * recta_r - angle_r * recta_i) / norm
    };
}

// The spin vector of the azimuthal part of the Born of the MC counterterms
// (get_mbar with mc_born_azimuth_phase): the unit vector v transverse to the
// mother in the Born partonic center-of-mass frame whose phase -exp(2 i
// (psi + phi)) (psi its azimuth in the helicity basis of the mother, phi the
// azimuth of the mother, zero along the beam) is <ij>/[ij] of the event.
// With the spin-correlated Born B(v) = k B k / (-k^2) the azimuthal part is
// then B / 2 - B(v). The phase takes the spinors of p_i (of p_i_hat below xi
// = 1e-8) and p_j, both rotated about y by pi for an incoming j on the right,
// and is that of k_perp (xij_aor) for 1 - y < 1e-12. v is zero for a mother
// without azimuthal correlation.
template <typename T>
KERNELSPEC void kernel_mcatnlo_spin_vector(
    FIn<T, 2> p,
    FIn<T, 2> p_born,
    FIn<T, 1> p_i_hat,
    FIn<T, 0> xi,
    FIn<T, 0> y,
    FIn<T, 1> k_perp,
    IIn<T, 0> index,
    IIn<T, 1> fks_i,
    IIn<T, 1> fks_j,
    IIn<T, 1> azimuthal,
    FOut<T, 1> v
) {
    for (int mu = 0; mu < 4; ++mu) {
        v[mu] = 0.;
    }
    std::size_t config = static_cast<std::size_t>(int(index));
    if (int(azimuthal[config]) == 0) {
        return;
    }
    if (1. - FVal<T>(y) < 1e-12) {
        auto k = load_mom<T>(k_perp);
        store_mom<T>(v, k);
        return;
    }
    std::size_t i = int(fks_i[config]), j = int(fks_j[config]);
    std::size_t father = j < i ? j : j - 1;
    // the boost along the beam into the Born partonic center-of-mass frame,
    // p_+ -> lambda p_+ and p_- -> p_- / lambda
    auto q1 = load_mom<T>(p_born[0]), q2 = load_mom<T>(p_born[1]);
    FVal<T> q_plus = q1[0] + q1[3] + q2[0] + q2[3];
    FVal<T> q_minus = q1[0] - q1[3] + q2[0] - q2[3];
    FVal<T> lambda = sqrt(q_minus / q_plus);
    auto to_frame = [&](FourMom<T> a) {
        FVal<T> plus = (a[0] + a[3]) * lambda, minus = (a[0] - a[3]) / lambda;
        FourMom<T> b;
        b[0] = (plus + minus) / 2.;
        b[1] = a[1];
        b[2] = a[2];
        b[3] = (plus - minus) / 2.;
        return b;
    };
    auto pi = to_frame(FVal<T>(xi) < 1e-8 ? load_mom<T>(p_i_hat) : load_mom<T>(p[i]));
    auto pj = to_frame(load_mom<T>(p[j]));
    if (j == 1) {
        pi[1] = -pi[1];
        pi[3] = -pi[3];
        pj[1] = -pj[1];
        pj[3] = -pj[3];
    }
    auto [phase_r, phase_i] = mcatnlo_azimuth_phase<T>(pi, pj);
    auto mother = to_frame(load_mom<T>(p_born[father]));
    FVal<T> length = sqrt(edot<T>(mother, mother));
    FVal<T> cth = mother[3] / length;
    FVal<T> sth = sqrt(max(FVal<T>(0.), FVal<T>(1. - cth * cth)));
    FVal<T> cph = 1., sph = 0.;
    if (sth != 0.) {
        cph = mother[1] / (length * sth);
        sph = mother[2] / (length * sth);
    }
    // -exp(2 i psi) = <ij>/[ij] exp(-2 i phi), phi = 0 for an incoming j
    FVal<T> er = phase_r, ei = phase_i;
    if (j >= 2) {
        FVal<T> cr = cph * cph - sph * sph, ci = -2. * cph * sph;
        er = cr * phase_r - ci * phase_i;
        ei = cr * phase_i + ci * phase_r;
    }
    FVal<T> psi = atan2(-ei, -er) / 2.;
    FVal<T> c = cos(psi), s = sin(psi);
    // the helicity basis e1 = (cos th cos ph, cos th sin ph, -sin th),
    // e2 = (-sin ph, cos ph, 0) of the mother
    FourMom<T> w;
    w[0] = 0.;
    w[1] = c * cth * cph - s * sph;
    w[2] = c * cth * sph + s * cph;
    w[3] = -c * sth;
    // back into the frame of the momenta
    FVal<T> plus = w[3] / lambda, minus = -w[3] * lambda;
    v[0] = (plus + minus) / 2.;
    v[1] = w[1];
    v[2] = w[2];
    v[3] = (plus - minus) / 2.;
}

// born_weights and born_spin_weights of get_mbar per NLO order: per
// configuration the Born order whose QCD counterterm is the order (-1 for
// none), f r B and f r (B / 2 - B(v)) with the share f of the color flow and
// the identical-particle ratio r, the azimuthal part zero for a mother
// without azimuthal correlation.
template <typename T>
KERNELSPEC void kernel_mcatnlo_born_weights(
    FIn<T, 1> born,
    FIn<T, 1> spin_correlated,
    FIn<T, 0> color_flow_factor,
    IIn<T, 0> index,
    IIn<T, 2> born_index,
    FIn<T, 1> factor,
    IIn<T, 1> azimuthal,
    FOut<T, 1> born_mc,
    FOut<T, 1> born_spin_mc
) {
    std::size_t config = static_cast<std::size_t>(int(index));
    FVal<T> f = FVal<T>(color_flow_factor) * FVal<T>(factor[config]);
    bool spin = int(azimuthal[config]) != 0;
    std::size_t orders = born_mc.size();
    for (std::size_t o = 0; o < orders; ++o) {
        int b = int(born_index[config][o]);
        if (b < 0) {
            born_mc[o] = 0.;
            born_spin_mc[o] = 0.;
            continue;
        }
        FVal<T> plain = born[b];
        born_mc[o] = f * plain;
        born_spin_mc[o] = spin
            ? FVal<T>(f * (plain / 2. - FVal<T>(spin_correlated[b])))
            : FVal<T>(0.);
    }
}

// The MC counterterms of compute_MCsubtraction_kl for one FKS history with
// include_gfun (as compute_MC_subt_term takes them) and a QCD splitting. The
// color partners of the mother in the Born color flow of the event are those
// of find_color_connectors (the Born legs that share a color line with it,
// one twice for a gluon mother connected to a single partner by both lines).
template <typename T>
KERNELSPEC void kernel_mcatnlo_mc_counterterm(
    FIn<T, 2> p,
    FIn<T, 2> p_born,
    FIn<T, 0> xi,
    FIn<T, 0> y,
    IIn<T, 0> index,
    IIn<T, 0> color_flow,
    FIn<T, 1> born,
    FIn<T, 1> born_spin,
    FIn<T, 0> scale_min,
    FIn<T, 0> scale_max,
    IIn<T, 1> fks_i,
    IIn<T, 1> fks_j,
    IIn<T, 2> types,
    FIn<T, 1> masses,
    IIn<T, 3> born_colors,
    IIn<T, 1> born_pdgs,
    FIn<T, 1> born_masses,
    FIn<T, 1> options,
    FOut<T, 2> mc,
    FOut<T, 1> z_out,
    IOut<T, 1> partners,
    FOut<T, 1> in_zone,
    FOut<T, 1> damping_out,
    FOut<T, 2> kernels,
    FOut<T, 1> shower_out,
    FOut<T, 1> g_factors,
    FOut<T, 0> q_mc_out
) {
    std::size_t orders = born.size();
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t o = 0; o < orders; ++o) {
            mc[c][o] = 0.;
        }
        z_out[c] = 0.;
        partners[c] = -1;
        in_zone[c] = 0.;
        damping_out[c] = 0.;
        kernels[c][0] = 0.;
        kernels[c][1] = 0.;
    }
    std::size_t config = static_cast<std::size_t>(int(index));
    std::size_t i = int(fks_i[config]), j = int(fks_j[config]);
    int i_type = int(types[config][0]), j_type = int(types[config][1]);
    int m_type = int(types[config][2]), j_pdg = int(types[config][3]);
    int shower = static_cast<int>(FVal<T>(options[0]));
    FVal<T> alsf = options[1], besf = options[2], alazi = options[3],
            beazi = options[4], delta_i = options[5], delta_o = options[6];
    FVal<T> xi_fks = xi, y_fks = y;
    // the mother in the Born, at the position of j there
    std::size_t father = j < i ? j : j - 1;
    auto pb1 = load_mom<T>(p_born[0]), pb2 = load_mom<T>(p_born[1]);
    auto p_father = load_mom<T>(p_born[father]);
    FourMom<T> q_born;
    for (int mu = 0; mu < 4; ++mu) {
        q_born[mu] = pb1[mu] + pb2[mu];
    }
    auto k = mcatnlo_kinematics<T>(
        p, p_father, q_born, xi_fks, y_fks, i, j, FVal<T>(masses[config]), shower
    );

    // compute_gfun
    FVal<T> delta = k.ileg <= 2 ? min(FVal<T>(1.), delta_i) : min(FVal<T>(1.), delta_o);
    FVal<T> gfactsf = mcatnlo_gfunction<T>(k.x, alsf, besf, 2.);
    FVal<T> gfactcl = mcatnlo_gfunction<T>(k.yij, alsf, -(1. - 0.9), 1.);
    FVal<T> gfactazi = 0.;
    if (alazi < 0.) {
        gfactazi = 1. - mcatnlo_gfunction<T>(k.yij, -alazi, beazi, delta);
    }

    // find_color_connectors
    std::size_t flow = static_cast<std::size_t>(int(color_flow));
    std::size_t n = p_born.size();
    int n_connect = 0;
    me_int_t connect[2] = {-1, -1};
    auto colors = born_colors[flow];
    int f1 = int(colors[father][0]), f2 = int(colors[father][1]);
    for (std::size_t b = 0; b < n; ++b) {
        if (b == father) {
            continue;
        }
        int b1 = int(colors[b][0]), b2 = int(colors[b][1]);
        if ((b1 == 0 && b2 == 0) || (f1 == 0 && f2 == 0)) {
            continue;
        }
        int ab1 = b1 < 0 ? -b1 : b1, ab2 = b2 < 0 ? -b2 : b2;
        int af1 = f1 < 0 ? -f1 : f1, af2 = f2 < 0 ? -f2 : f2;
        bool shared = (b1 != 0 && (ab1 == af1 || ab1 == af2)) ||
            (b2 != 0 && (ab2 == af1 || ab2 == af2));
        if (shared && n_connect < 2) {
            connect[n_connect] = static_cast<me_int_t>(b);
            ++n_connect;
        }
    }
    if (n_connect == 1 && int(born_pdgs[father]) == 21) {
        connect[1] = connect[0];
        n_connect = 2;
    }

    FVal<T> q_mc = mcatnlo_q_mc<T>(k);
    auto [z, xi_shower, jac] = mcatnlo_shower_variables<T>(k);
    shower_out[0] = xi_shower;
    shower_out[1] = jac;
    q_mc_out = q_mc;
    bool collinear = 1. - y_fks < MCATNLO_LIMIT && xi_fks >= MCATNLO_LIMIT;
    bool nonsoft = xi_fks >= MCATNLO_LIMIT;
    FVal<T> smin = scale_min, smax = scale_max;
    // compute_damping_weight, the same for every connection
    FVal<T> damping = 1. - mcatnlo_emscafun<T>((q_mc - smin) / (smax - smin), 1.);
    bool kernels_done = false, any_zone = false;
    FVal<T> xkern = 0., xkernazi = 0.;
    for (int c = 0; c < n_connect; ++c) {
        partners[c] = connect[c];
        if (c == 1 && connect[1] == connect[0]) {
            z_out[1] = z_out[0];
            in_zone[1] = in_zone[0];
            damping_out[1] = damping_out[0];
            kernels[1][0] = kernels[0][0];
            kernels[1][1] = kernels[0][1];
            for (std::size_t o = 0; o < orders; ++o) {
                mc[1][o] = mc[0][o];
            }
            continue;
        }
        std::size_t partner = static_cast<std::size_t>(connect[c]);
        auto p_partner = load_mom<T>(p_born[partner]);
        FVal<T> e0sq = ldot<T>(p_father, p_partner);
        FourMom<T> pair;
        for (int mu = 0; mu < 4; ++mu) {
            pair[mu] = p_father[mu] + p_partner[mu];
        }
        FVal<T> mass = born_masses[partner];
        bool zone = mcatnlo_in_zone<T>(
            k,
            z,
            xi_shower,
            q_mc,
            e0sq,
            lsquare<T>(pair),
            mass * mass,
            partner >= 2,
            smax
        );
        z_out[c] = z;
        damping_out[c] = damping;
        in_zone[c] = zone ? 1. : 0.;
        if (!zone) {
            continue;
        }
        any_zone = true;
        if (!kernels_done) {
            auto [kern, kernazi] = mcatnlo_splitting_kernels<T>(
                k, i_type, j_type, m_type, j_pdg, z, xi_shower, jac, collinear, nonsoft
            );
            xkern = kern * gfactsf;
            xkernazi = kernazi * gfactazi * gfactsf;
            kernels_done = true;
        }
        kernels[c][0] = xkern;
        kernels[c][1] = xkernazi;
        for (std::size_t o = 0; o < orders; ++o) {
            mc[c][o] =
                (xkern * FVal<T>(born[o]) + xkernazi * FVal<T>(born_spin[o])) * damping;
        }
    }
    // the G replacement vanishes at the shower scale with the damping averaged
    // over the connections
    if (n_connect > 0) {
        gfactsf = 1. - (1. - gfactsf) * damping;
    }
    g_factors[0] = gfactsf;
    g_factors[1] = gfactcl;
    g_factors[2] = gfactazi;
    FVal<T> norm = xi_fks * xi_fks * (1. - y_fks);
    for (int c = 0; c < 2; ++c) {
        for (std::size_t o = 0; o < orders; ++o) {
            mc[c][o] = any_zone && norm != 0. ? FVal<T>(mc[c][o] / norm) : FVal<T>(0.);
        }
    }
}

} // namespace kernels
} // namespace madspace
