#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// The MC masses of the events of MC@NLO, put_on_MC_mshell of add_write_info.f
// of MadFKS after the regeneration of the event with the masses of the
// generation: put_on_MC_mshell_Hevout and put_on_MC_mshell_Hevin for the pair
// of the H event, put_on_MC_mshell_in (getxmss_madfks) for the incoming
// partons, with the fallback to the event of MadGraph where one fails. The
// kinds of event: 0 an S event, 1 an H event with a final-state emitter j, 2
// one with an incoming emitter.

constexpr int MCATNLO_MASS_SHELL_PARTICLES_MAX = 16;

// boost along z with the sign of boostwdir2 of MadFKS along (0, 0, 1): E' = E
// cosh(y) - p_z sinh(y), so that y = ybst_til_tolab of MadFKS takes the c.m.
// frame to the lab. On the light cone as boost_z_onshell of MadFKS: cosh and
// sinh mix the components, and a boost to the c.m. frame and back then loses
// momentum conservation by the rounding times x1 / x2
template <typename T>
KERNELSPEC void mcatnlo_mass_boost(FVal<T>* p, FVal<T> y) {
    FVal<T> scale = exp(-y);
    FVal<T> plus = (p[0] + p[3]) * scale;
    FVal<T> minus = (p[0] - p[3]) / scale;
    p[0] = 0.5 * (plus + minus);
    p[3] = 0.5 * (plus - minus);
}

// the same for a massless momentum, whose smaller component comes from the
// transverse momentum, as E - |p_z| of a forward one is only its rounding
template <typename T>
KERNELSPEC void mcatnlo_massless_boost(FVal<T>* p, FVal<T> y) {
    FVal<T> pt2 = p[1] * p[1] + p[2] * p[2];
    FVal<T> large = p[0] + fabs(p[3]);
    FVal<T> small = large > 0. ? pt2 / large : FVal<T>(0.);
    FVal<T> scale = exp(-y);
    FVal<T> plus = (p[3] < 0. ? small : large) * scale;
    FVal<T> minus = (p[3] < 0. ? large : small) / scale;
    p[0] = 0.5 * (plus + minus);
    p[3] = 0.5 * (plus - minus);
}

// getxmss_madfks (donotforce false): the momenta along z of the incoming
// partons with masses xm1 and xm2 at shat in their c.m. frame, whose boost to
// the lab is ycm (ybst_til_tolab). Where they would travel in the same
// direction in the lab, the mass of one is lowered once (by the factor 0.98 of
// the limit), else the procedure fails. True for mfail = 0, the masses as
// getxmss_madfks leaves them.
template <typename T>
KERNELSPEC bool mcatnlo_getxmss(
    FVal<T> shat, FVal<T> ycm, FVal<T>& xm1, FVal<T>& xm2, FVal<T>& p13, FVal<T>& p23
) {
    const double fact = 0.98;
    FVal<T> sqs = sqrt(shat);
    FVal<T> xm1s = xm1, xm2s = xm2;
    FVal<T> ytmp = ycm;
    bool idone = false;
    while (true) {
        FVal<T> norm2 =
            (shat - 2. * (xm1 * xm1 + xm2 * xm2) +
             (xm1 * xm1 - xm2 * xm2) * (xm1 * xm1 - xm2 * xm2) / shat) /
            4.;
        FVal<T> norm = sqrt(norm2);
        p13 = norm;
        p23 = -norm;
        FVal<T> e1 = sqrt(p13 * p13 + xm1 * xm1);
        FVal<T> e2 = sqrt(p23 * p23 + xm2 * xm2);
        FVal<T> p13p = p13 * cosh(ytmp) - e1 * sinh(ytmp);
        FVal<T> p23p = p23 * cosh(ytmp) - e2 * sinh(ytmp);
        // sign(1, x) of Fortran, -1 for a negative zero as copysign
        bool s1 = !(p13p < 0. || (p13p == 0. && std::signbit(p13p)));
        bool s2 = !(p23p < 0. || (p23p == 0. && std::signbit(p23p)));
        int ileg = 0;
        FVal<T> xif = 0.;
        if (s1 && !s2) {
            p13 = norm;
            return true;
        } else if (!s1 && !s2) {
            // MadFKS stops for a wrong sign of y
            if (ytmp < 0.) {
                return false;
            }
            ileg = 1;
            xif = xm2 * xm2 / shat;
        } else if (s1 && s2) {
            if (ytmp > 0.) {
                return false;
            }
            ileg = 2;
            xif = xm1 * xm1 / shat;
        } else {
            return false;
        }
        FVal<T> sol = xif + cosh(2. * ytmp) -
            sqrt(2.) * cosh(ytmp) * sqrt(cosh(2. * ytmp) - 1. + 2. * xif);
        if (sol <= 0. || idone) {
            // the massless event to the Monte Carlo
            xm1 = 0.;
            xm2 = 0.;
            p13 = sqs / 2.;
            p23 = -sqs / 2.;
            return false;
        }
        if (ileg == 1) {
            xm1 = fact * sqrt(sol * shat);
            if (xm1 > xm1s) {
                return false;
            }
        } else {
            xm2 = fact * sqrt(sol * shat);
            if (xm2 > xm2s) {
                return false;
            }
        }
        idone = true;
    }
}

// put_on_MC_mshell_in: the incoming partons of p (c.m. frame) on the masses
// xm1 and xm2, at shat and the boost ycm to the lab
template <typename T>
KERNELSPEC bool mcatnlo_mass_in(
    FVal<T> (*p)[4], FVal<T> shat, FVal<T> ycm, FVal<T>& xm1, FVal<T>& xm2
) {
    if (p[0][0] < 0.) {
        return false;
    }
    if (shat <= (xm1 + xm2) * (xm1 + xm2)) {
        return false;
    }
    FVal<T> p13, p23;
    if (!mcatnlo_getxmss<T>(shat, ycm, xm1, xm2, p13, p23)) {
        return false;
    }
    p[0][3] = p13;
    p[1][3] = p23;
    p[0][0] = sqrt(xm1 * xm1 + p13 * p13);
    p[1][0] = sqrt(xm2 * xm2 + p23 * p23);
    return true;
}

// xkin_2body: energies and moduli of the momenta of a two-body decay with
// masses xm1 and xm2 of the momentum (Q0, Qv along z), the first at the angle
// with cosine cth1 to it; ifail per solution s = +1 (index 1), -1 (index 0).
// MadFKS tests cth1 > 0 twice, so its second branch never applies, as here.
template <typename T>
KERNELSPEC void mcatnlo_xkin_2body(
    FVal<T> q0,
    FVal<T> qv,
    FVal<T> xm1,
    FVal<T> xm2,
    FVal<T> cth1,
    FVal<T>* e1,
    FVal<T>* p1,
    bool* fail
) {
    fail[0] = false;
    fail[1] = false;
    FVal<T> q02 = q0 * q0, qv2 = qv * qv;
    FVal<T> delta = (q02 - qv2) + xm1 * xm1 - xm2 * xm2;
    FVal<T> den = q02 - qv2 * cth1 * cth1;
    FVal<T> arg = delta * delta - 4. * xm1 * xm1 * den;
    if (arg < 0.) {
        fail[0] = true;
        fail[1] = true;
        return;
    }
    FVal<T> xa = q0 * delta / (2. * den);
    FVal<T> xb = qv * fabs(cth1) * sqrt(arg) / (2. * den);
    e1[1] = xa + xb;
    e1[0] = xa - xb;
    if (cth1 > 0.) {
        for (int s = 0; s < 2; ++s) {
            if (delta - 2. * q0 * e1[s] > 0.) {
                fail[s] = true;
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (fail[s]) {
            continue;
        }
        if (e1[s] < xm1) {
            fail[s] = true;
            continue;
        }
        FVal<T> p1sq = e1[s] * e1[s] - xm1 * xm1;
        if (p1sq < 0.) {
            fail[s] = true;
            continue;
        }
        p1[s] = sqrt(p1sq);
        FVal<T> e2 = q0 - e1[s];
        if (e2 < xm2) {
            fail[s] = true;
            continue;
        }
        if (e2 * e2 - xm2 * xm2 < 0.) {
            fail[s] = true;
        }
    }
}

// put_on_MC_mshell_Hevout: i and j of the final state (c.m. frame) on the
// masses xmi and xmj at fixed p_i + p_j. The one with the larger projection of
// its three-momentum on that of p_i + p_j keeps its direction and gets the
// energy of the solution of xkin_2body closest to its own (MadFKS rotates
// p_i + p_j onto z and back, which keeps that direction).
template <typename T>
KERNELSPEC bool
mcatnlo_mass_hevout(FVal<T> (*p)[4], int i, int j, FVal<T> xmi, FVal<T> xmj) {
    FVal<T> pipj[4];
    for (int k = 0; k < 4; ++k) {
        pipj[k] = p[i][k] + p[j][k];
    }
    FVal<T> qv2 = pipj[1] * pipj[1] + pipj[2] * pipj[2] + pipj[3] * pipj[3];
    FVal<T> q2 = pipj[0] * pipj[0] - qv2;
    if (q2 < (xmi + xmj) * (xmi + xmj)) {
        // MadFKS stops
        return false;
    }
    FVal<T> q0 = pipj[0], qv = sqrt(qv2);
    auto project = [&](int a) {
        return pipj[1] * p[a][1] + pipj[2] * p[a][2] + pipj[3] * p[a][3];
    };
    int first = i, second = j;
    FVal<T> xm1 = xmi, xm2 = xmj;
    if (!(project(i) > project(j))) {
        first = j;
        second = i;
        xm1 = xmj;
        xm2 = xmi;
    }
    FVal<T> p1v = sqrt(
        p[first][1] * p[first][1] + p[first][2] * p[first][2] +
        p[first][3] * p[first][3]
    );
    FVal<T> cth1 = qv > 0. && p1v > 0. ? project(first) / (qv * p1v) : FVal<T>(1.);
    FVal<T> e1[2], p1[2];
    bool fail[2];
    mcatnlo_xkin_2body<T>(q0, qv, xm1, xm2, cth1, e1, p1, fail);
    int s;
    if (fail[0] && fail[1]) {
        return false;
    } else if (fail[1]) {
        s = 0;
    } else if (fail[0]) {
        s = 1;
    } else {
        s = fabs(p[first][0] - e1[1]) < fabs(p[first][0] - e1[0]) ? 1 : 0;
    }
    FVal<T> scale = p1v > 0. ? p1[s] / p1v : FVal<T>(0.);
    p[first][0] = e1[s];
    for (int k = 1; k < 4; ++k) {
        p[first][k] = p[first][k] * scale;
    }
    for (int k = 0; k < 4; ++k) {
        p[second][k] = pipj[k] - p[first][k];
    }
    return true;
}

// put_on_MC_mshell_Hevin: the H event of an incoming emitter in its c.m.
// frame, i on the mass xmi at fixed three-momentum, shat raised to
// (E_in - E_i + E_i')^2, then the incoming partons on their masses at the
// boost ycm (ybst_til_tolab - ybst_til_tocm) to the lab
template <typename T>
KERNELSPEC bool mcatnlo_mass_hevin(
    FVal<T> (*p)[4],
    int i,
    FVal<T> xmi,
    FVal<T> shat,
    FVal<T> ycm,
    FVal<T> stot,
    FVal<T>& xm1,
    FVal<T>& xm2
) {
    if (p[0][0] < 0.) {
        return false;
    }
    FVal<T> q0 = p[0][0] + p[1][0] - p[i][0];
    FVal<T> k2 = p[i][1] * p[i][1] + p[i][2] * p[i][2] + p[i][3] * p[i][3];
    FVal<T> ek = sqrt(xmi * xmi + k2);
    FVal<T> shatp = (q0 + ek) * (q0 + ek);
    if (shatp < shat * 0.9999) {
        // MadFKS stops
        return false;
    } else if (shatp <= shat) {
        shatp = shat;
    }
    if (shatp >= stot) {
        return false;
    }
    FVal<T> p13, p23;
    if (!mcatnlo_getxmss<T>(shatp, ycm, xm1, xm2, p13, p23)) {
        return false;
    }
    p[0][3] = p13;
    p[1][3] = p23;
    p[0][0] = sqrt(xm1 * xm1 + p13 * p13);
    p[1][0] = sqrt(xm2 * xm2 + p23 * p23);
    p[i][0] = ek;
    return true;
}

// kernel_mcatnlo_mass_shell: the event of a row on the MC masses of its mass
// set (put_on_MC_mshell of MadFKS) from its regeneration with the masses of
// the generation (momenta, lab frame, generated nonzero where it succeeded),
// else the event of MadGraph with its masses. The lab is the frame of the
// incoming partons of the regeneration boosted along z (massless incoming
// partons), ecm the energy of the check against the sum emsum of the masses
// of the generation, sqrt(2 min(p1.p2)) of the event and the Born of
// MadGraph. Where an incoming parton has more energy than its beam after the
// boost, MadFKS writes the event in its c.m. frame, as here (status 2).
template <typename T>
KERNELSPEC void kernel_mcatnlo_mass_shell(
    FIn<T, 2> momenta,
    FIn<T, 0> generated,
    FIn<T, 2> mg_momenta,
    FIn<T, 0> ecm,
    IIn<T, 0> set,
    IIn<T, 1> kinds,
    IIn<T, 1> fks_i,
    IIn<T, 1> fks_j,
    FIn<T, 1> emsum,
    FIn<T, 2> mc_masses,
    FIn<T, 2> mg_masses,
    FIn<T, 1> beams,
    FOut<T, 2> momenta_out,
    FOut<T, 1> masses_out,
    IOut<T, 0> status_out
) {
    const int m = static_cast<int>(momenta.size());
    int k = int(set);
    auto fallback = [&](int status) {
        for (int a = 0; a < m; ++a) {
            for (int c = 0; c < 4; ++c) {
                momenta_out[a][c] = mg_momenta[a][c];
            }
            masses_out[a] = k >= 0 ? FVal<T>(mg_masses[k][a]) : FVal<T>(0.);
        }
        status_out = status;
    };
    if (k < 0) {
        fallback(1);
        return;
    }
    int kind = int(kinds[k]);
    if (!(generated > 0.) || ecm < 0.99 * FVal<T>(emsum[k]) ||
        m > MCATNLO_MASS_SHELL_PARTICLES_MAX) {
        fallback(1);
        return;
    }
    FVal<T> p[MCATNLO_MASS_SHELL_PARTICLES_MAX][4],
        masses[MCATNLO_MASS_SHELL_PARTICLES_MAX];
    for (int a = 0; a < m; ++a) {
        for (int c = 0; c < 4; ++c) {
            p[a][c] = momenta[a][c];
        }
        masses[a] = mc_masses[k][a];
    }
    // the c.m. frame of the incoming partons, ycm the boost of boostwdir2
    // back to the lab
    FVal<T> plus = 2. * p[0][0];
    FVal<T> minus = 2. * p[1][0];
    if (!(plus > 0.) || !(minus > 0.)) {
        fallback(1);
        return;
    }
    FVal<T> ycm = -0.5 * log(plus / minus);
    // the incoming partons and i of the generation are massless
    for (int a = 0; a < m; ++a) {
        if (a < 2 || (kind != 0 && a == int(fks_i[k]))) {
            mcatnlo_massless_boost<T>(p[a], -ycm);
        } else {
            mcatnlo_mass_boost<T>(p[a], -ycm);
        }
    }
    FVal<T> shat = plus * minus;
    FVal<T> xm1 = masses[0], xm2 = masses[1];
    bool ok = true;
    if (kind == 1) {
        int i = int(fks_i[k]), j = int(fks_j[k]);
        ok = mcatnlo_mass_hevout<T>(p, i, j, masses[i], masses[j]) &&
            mcatnlo_mass_in<T>(p, shat, ycm, xm1, xm2);
    } else if (kind == 2) {
        int i = int(fks_i[k]);
        ok = mcatnlo_mass_hevin<T>(
            p, i, masses[i], shat, ycm, 4. * beams[0] * beams[1], xm1, xm2
        );
    } else {
        ok = mcatnlo_mass_in<T>(p, shat, ycm, xm1, xm2);
    }
    if (!ok) {
        fallback(1);
        return;
    }
    masses[0] = xm1;
    masses[1] = xm2;
    FVal<T> lab[MCATNLO_MASS_SHELL_PARTICLES_MAX][4];
    for (int a = 0; a < m; ++a) {
        for (int c = 0; c < 4; ++c) {
            lab[a][c] = p[a][c];
        }
        mcatnlo_mass_boost<T>(lab[a], ycm);
    }
    int status = 0;
    if (lab[0][0] > beams[0] || lab[1][0] > beams[1]) {
        status = 2;
    }
    for (int a = 0; a < m; ++a) {
        for (int c = 0; c < 4; ++c) {
            momenta_out[a][c] = status == 2 ? p[a][c] : lab[a][c];
        }
        masses_out[a] = masses[a];
    }
    status_out = status;
}

} // namespace kernels
} // namespace madspace
