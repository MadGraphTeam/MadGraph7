#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// The matrix element with the polarization of a massless vector boson replaced by the
// real vector v, from its helicity-flip interference F = M_{-h} M_h^* at the reference
// helicity h. The polarization vectors of HELAS (vxxxxx), as they enter the amplitude,
// are h x + i s y with s = 1 for an outgoing and -1 for an incoming leg and orthogonal
// real vectors x and y of length 1 / sqrt(2). So the coefficients of v are
// c_h = h a + i s b with a = v.x and b = -v.y, and
//     |v.M|^2 = (a^2 + b^2) |M|^2 + 2 Re(c_{-h} c_h^* F),
// where |M|^2 is summed over both helicities.
template <typename T>
KERNELSPEC void kernel_helicity_flip_correlation(
    FIn<T, 2> momenta,
    IIn<T, 0> spin_leg,
    FIn<T, 1> spin_vector,
    FIn<T, 1> squared_orders,
    FIn<T, 3> helicity_flip,
    ISIn<T, 1> flip_legs,
    ISIn<T, 1> flip_signs,
    FOut<T, 1> spin_correlated
) {
    for (std::size_t o = 0; o < spin_correlated.size(); ++o) {
        spin_correlated[o] = 0.;
    }
    IVal<T> leg_of_point = spin_leg;
    for (std::size_t k = 0; k < flip_legs.size(); ++k) {
        std::size_t leg = single_index(flip_legs[k]);
        me_int_t sign = single_index(flip_signs[k]);
        // (points without a weight can have no energy)
        FVal<T> safe_energy = max(FVal<T>(momenta[leg][0]), 1e-300);
        FVal<T> px = momenta[leg][1], py = momenta[leg][2], pz = momenta[leg][3];
        FVal<T> pt = sqrt(px * px + py * py);
        auto along_z = pt == 0.;
        FVal<T> pt_safe = where(along_z, FVal<T>(1.), pt);
        FVal<T> cos_theta = where(along_z, FVal<T>(1.), pz / safe_energy);
        FVal<T> cos_phi = where(along_z, FVal<T>(1.), px / pt_safe);
        FVal<T> sin_phi = where(along_z, FVal<T>(0.), py / pt_safe);
        FVal<T> y_sign = where(along_z & (pz < 0.), FVal<T>(-1.), FVal<T>(1.));
        FVal<T> vx = spin_vector[1], vy = spin_vector[2], vz = spin_vector[3];
        FVal<T> a = SQRT_HALF *
            (vz * pt / safe_energy - cos_theta * (vx * cos_phi + vy * sin_phi));
        FVal<T> b = SQRT_HALF * y_sign * (vx * sin_phi - vy * cos_phi);
        auto selected = leg_of_point == static_cast<me_int_t>(leg);
        for (std::size_t o = 0; o < spin_correlated.size(); ++o) {
            FVal<T> value = (a * a + b * b) * squared_orders[o] +
                2. *
                    ((b * b - a * a) * helicity_flip[o][k][0] -
                     2. * double(sign) * a * b * helicity_flip[o][k][1]);
            spin_correlated[o] = where(selected, value, FVal<T>(spin_correlated[o]));
        }
    }
}

} // namespace kernels
} // namespace madspace
