#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// The reference scale of the shower of MC@NLO in MadFKS: get_global_ref_scale
// of scale_module.f90, the smallest scale of the clustering of
// cluster_and_reweight in Template/NLO/SubProcesses/cluster.f with
// for_mcatnlo_scale, for the n-body kinematics (the Born and its
// configurations of born_conf.inc). The routines of cluster.f are ported one by
// one: cluster with cluster_one_step, cluster_scale, dj_clus, djb_clus,
// IsBreitWigner, remove_confs_BW, update_momenta (boostx, constr, rotate),
// set_cluster_conf, set_cluster_pdg_2_1_process, update_cluster_scales and
// Reweighting with matching_particles, startQCDvertex and IR_cluster. The
// tables of iforest_to_list come from MCatNLOReferenceScale.

// the largest number of Born particles of the clustering
constexpr int MCATNLO_CLUSTER_MAX = 12;
// sets of configurations, as the bits of words of 31 configurations, and the
// largest number of words
constexpr int MCATNLO_CLUSTER_BITS = 31;
constexpr int MCATNLO_CLUSTER_WORDS = 512;

// particle types of set_particle_type: bits 0 (massless octet), 1 (massless
// triplet), 2 (massive triplet), 3 (external massless singlet), 4 (other
// singlet), 5 (massive octet)
KERNELSPEC inline bool mcatnlo_cluster_massless(int type) {
    return (type & 1) != 0 || (type & 2) != 0 || (type & 8) != 0;
}

KERNELSPEC inline bool mcatnlo_cluster_massive(int type) {
    return (type & 4) != 0 || (type & 16) != 0 || (type & 32) != 0;
}

KERNELSPEC inline int mcatnlo_cluster_popcount(int x) {
    int count = 0;
    for (; x > 0; x &= x - 1) {
        ++count;
    }
    return count;
}

// get_clustering_type, 0 for an unknown one
KERNELSPEC inline int mcatnlo_clustering_type(int c0, int c1, int c2) {
    bool l0 = mcatnlo_cluster_massless(c0), l1 = mcatnlo_cluster_massless(c1),
         l2 = mcatnlo_cluster_massless(c2);
    bool m0 = mcatnlo_cluster_massive(c0), m1 = mcatnlo_cluster_massive(c1),
         m2 = mcatnlo_cluster_massive(c2);
    if (l0 && l1 && l2) {
        return 1;
    }
    if (m0 && l1 && m2) {
        return 2;
    }
    if (m0 && m1 && l2) {
        return 3;
    }
    if (l0 && m1 && l2) {
        return 4;
    }
    if (l0 && l1 && m2) {
        return 5;
    }
    if (l0 && m1 && m2) {
        return 6;
    }
    if (m0 && m1 && m2) {
        return 7;
    }
    if (m0 && l1 && l2) {
        return 8;
    }
    return 0;
}

template <typename T>
KERNELSPEC FVal<T> mcatnlo_cluster_dot(const FVal<T>* a, const FVal<T>* b) {
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
}

// djb_clus
template <typename T>
KERNELSPEC FVal<T> mcatnlo_djb_clus(const FVal<T>* p, bool lepton) {
    FVal<T> d = lepton
        ? FVal<T>(max(p[0], FVal<T>(0.)) * max(p[0], FVal<T>(0.)))
        : FVal<T>((p[0] - p[3]) * (p[0] + p[3]));
    return d < 0. ? FVal<T>(0.) : d;
}

// dj_clus, with the masses p[4] and D = 1 (as setrun of MadFKS sets it)
template <typename T>
KERNELSPEC FVal<T>
mcatnlo_dj_clus(const FVal<T>* p1, const FVal<T>* p2, bool lepton, int maxjetflavor) {
    FVal<T> m1 = p1[4], m2 = p2[4];
    if (lepton) {
        FVal<T> p1a = sqrt(p1[1] * p1[1] + p1[2] * p1[2] + p1[3] * p1[3]);
        FVal<T> p2a = sqrt(p2[1] * p2[1] + p2[2] * p2[2] + p2[3] * p2[3]);
        if (p1a * p2a != 0.) {
            FVal<T> costh =
                (p1[1] * p2[1] + p1[2] * p2[2] + p1[3] * p2[3]) / (p1a * p2a);
            return 2. * min(FVal<T>(p1[0] * p1[0]), FVal<T>(p2[0] * p2[0])) *
                max(FVal<T>(1. - costh), FVal<T>(0.));
        }
        return 0.;
    }
    if (m1 < 1. && ((m2 >= 3. && maxjetflavor > 4) || (m2 >= 1. && maxjetflavor > 3))) {
        return mcatnlo_djb_clus<T>(p1, lepton) * (1. + 1e-6);
    }
    if (m2 < 1. && ((m1 >= 3. && maxjetflavor > 4) || (m1 >= 1. && maxjetflavor > 3))) {
        return mcatnlo_djb_clus<T>(p2, lepton) * (1. + 1e-6);
    }
    FVal<T> pt1 = p1[1] * p1[1] + p1[2] * p1[2];
    FVal<T> pt2 = p2[1] * p2[1] + p2[2] * p2[2];
    if (pt1 == 0. || pt2 == 0.) {
        return 0.;
    }
    FVal<T> p1a = sqrt(pt1 + p1[3] * p1[3]);
    FVal<T> p2a = sqrt(pt2 + p2[3] * p2[3]);
    FVal<T> eta1 = 0.5 * log((p1a + p1[3]) / (p1a - p1[3]));
    FVal<T> eta2 = 0.5 * log((p2a + p2[3]) / (p2a - p2[3]));
    FVal<T> dj = max(m1, m2) * max(m1, m2) +
        min(pt1, pt2) * 2. *
            (cosh(eta1 - eta2) - (p1[1] * p2[1] + p1[2] * p2[2]) / sqrt(pt1 * pt2));
    if (dj < 0. || dj != dj) {
        dj = 0.;
    }
    return dj;
}

// boostx of ALOHA: p from the rest frame of q into the frame of q
template <typename T>
KERNELSPEC void mcatnlo_boostx(const FVal<T>* p, const FVal<T>* q, FVal<T>* out) {
    FVal<T> qq = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (qq != 0.) {
        FVal<T> pq = p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
        FVal<T> m = sqrt(q[0] * q[0] - qq);
        FVal<T> lf = ((q[0] - m) * pq / qq + p[0]) / m;
        out[0] = (p[0] * q[0] + pq) / m;
        out[1] = p[1] + q[1] * lf;
        out[2] = p[2] + q[2] * lf;
        out[3] = p[3] + q[3] * lf;
    } else {
        for (int i = 0; i < 4; ++i) {
            out[i] = p[i];
        }
    }
}

// the rotation of constr and rotate of cluster.f, which takes p1 onto p2
template <typename T>
struct MCatNLORotation {
    FVal<T> n[4], nn2, ct, st;
};

template <typename T>
KERNELSPEC MCatNLORotation<T> mcatnlo_constr(const FVal<T>* p1, const FVal<T>* p2) {
    MCatNLORotation<T> r;
    r.ct = p1[1] * p2[1] + p1[2] * p2[2] + p1[3] * p2[3];
    r.ct = r.ct / sqrt(p1[1] * p1[1] + p1[2] * p1[2] + p1[3] * p1[3]);
    r.ct = r.ct / sqrt(p2[1] * p2[1] + p2[2] * p2[2] + p2[3] * p2[3]);
    FVal<T> mct = r.ct;
    if (mct - 1. > 0.) {
        mct = 0.;
    }
    r.st = sqrt(1. - mct * mct);
    r.n[0] = 0.;
    r.n[1] = p1[2] * p2[3] - p1[3] * p2[2];
    r.n[2] = p1[3] * p2[1] - p1[1] * p2[3];
    r.n[3] = p1[1] * p2[2] - p1[2] * p2[1];
    r.nn2 = r.n[1] * r.n[1] + r.n[2] * r.n[2] + r.n[3] * r.n[3];
    if (r.nn2 <= 1e-34) {
        r.nn2 = 0.;
    }
    return r;
}

template <typename T>
KERNELSPEC void
mcatnlo_rotate(const FVal<T>* p1, const MCatNLORotation<T>& r, FVal<T>* out) {
    if (r.nn2 == 0.) {
        for (int i = 0; i < 4; ++i) {
            out[i] = p1[i];
        }
        return;
    }
    FVal<T> nn = sqrt(r.nn2);
    FVal<T> na = (r.n[1] * p1[1] + r.n[2] * p1[2] + r.n[3] * p1[3]) / r.nn2;
    FVal<T> at[4], ap[4], cr[4];
    for (int i = 1; i < 4; ++i) {
        at[i] = r.n[i] * na;
        ap[i] = p1[i] - at[i];
    }
    cr[1] = r.n[2] * ap[3] - r.n[3] * ap[2];
    cr[2] = r.n[3] * ap[1] - r.n[1] * ap[3];
    cr[3] = r.n[1] * ap[2] - r.n[2] * ap[1];
    out[0] = p1[0];
    for (int i = 1; i < 4; ++i) {
        out[i] = at[i] + r.ct * ap[i] + r.st / nn * cr[i];
    }
}

// IR_cluster: whether the branching may hold an IR singularity
KERNELSPEC inline bool mcatnlo_ir_cluster(
    int imo, int da1, int da2, double mass_imo, bool final_state, int maxjetflavor
) {
    int a1 = da1 < 0 ? -da1 : da1, a2 = da2 < 0 ? -da2 : da2;
    int amo = imo < 0 ? -imo : imo;
    if (final_state) {
        if ((da1 == 21 && da2 == imo) || (da2 == 21 && da1 == imo)) {
            return true;
        }
        return a1 <= maxjetflavor && da1 + da2 == 0 && mass_imo == 0.;
    }
    if (da2 == 21 && a1 == amo) {
        return true;
    }
    return a2 <= maxjetflavor &&
        ((da1 == 21 && amo == a2) || (a1 == a2 && mass_imo == 0.));
}

// The reference scale at the Born momenta p for the integration channel
// (Born configuration) iconfig. Per configuration c the tables of
// iforest_to_list: cl_list[c][b] the masks of the 2 nbr branchings (b from 1,
// the reversed t-channels after the first nbr), cl_pdg[c][k][b] the PDG codes
// of their mother (k = 0) and daughters with their colors cl_color and masses
// cl_mass, qcd_mask[c][b], and the forest (the daughters and the s-channel
// PDG code per propagator) and the masses and widths of its propagators for
// IsBreitWigner. cl_type[mask] is the type of a clustered particle,
// conf_sets[w][mask] the configurations that have the branching, as bits. The
// external PDG codes, colors, masses and types ext_*. Where several
// configurations remain after the clustering and the channel is not among
// them the first is taken (MadFKS cycles through them with a counter). Zero
// where no clustering is found (MadFKS stops there).
template <typename T>
KERNELSPEC FVal<T> mcatnlo_reference_scale(
    FIn<T, 2> p,
    int iconfig,
    IIn<T, 2> cl_list,
    IIn<T, 3> cl_pdg,
    IIn<T, 3> cl_color,
    FIn<T, 3> cl_mass,
    IIn<T, 2> qcd_mask,
    IIn<T, 1> cl_type,
    IIn<T, 2> conf_sets,
    IIn<T, 3> forest,
    FIn<T, 3> props,
    IIn<T, 1> ext_pdg,
    IIn<T, 1> ext_color,
    FIn<T, 1> ext_mass,
    IIn<T, 1> ext_type,
    bool lepton,
    int maxjetflavor,
    FVal<T> bwcutoff,
    bool partonic_frame
) {
    constexpr int MAX = MCATNLO_CLUSTER_MAX;
    const int next = static_cast<int>(p.size());
    const int nbr = next - 3;
    const int nconf = static_cast<int>(cl_list.size());
    // externals (1-based as in cluster.f), in the partonic center-of-mass
    // frame where MadFKS clusters the Born (the sign of p_z enters
    // cluster_scale), or as they are, as it clusters the real process of an
    // incoming emitter in the frame of the Born
    FVal<T> pcl[MAX + 1][5];
    int imap[MAX + 1], ptype[MAX + 1];
    FVal<T> e_in = FVal<T>(p[0][0]) + FVal<T>(p[1][0]);
    FVal<T> z_in = FVal<T>(p[0][3]) + FVal<T>(p[1][3]);
    FVal<T> ch = 1., sh = 0.;
    bool boost = partonic_frame && z_in != 0.;
    if (boost) {
        FVal<T> m_in = sqrt((e_in - z_in) * (e_in + z_in));
        ch = e_in / m_in;
        sh = z_in / m_in;
    }
    for (int i = 1; i <= next; ++i) {
        for (int k = 0; k < 4; ++k) {
            pcl[i][k] = p[i - 1][k];
        }
        if (boost) {
            FVal<T> e = pcl[i][0], z = pcl[i][3];
            pcl[i][0] = ch * e - sh * z;
            pcl[i][3] = ch * z - sh * e;
        }
        pcl[i][4] = fabs(FVal<T>(ext_mass[i - 1]));
        imap[i] = 1 << (i - 1);
        ptype[i] = int(ext_type[i - 1]);
    }
    // IsBreitWigner on the forest of the channel
    int bw_mask[MAX + 1], bw_pdg[MAX + 1], nbw = 0;
    {
        FVal<T> xp[2 * MAX + 2][4];
        bool onbw[MAX + 1];
        FVal<T> mass[MAX + 1];
        auto at = [&](int i) -> FVal<T>* { return xp[i + MAX]; };
        for (int i = 1; i <= next; ++i) {
            for (int k = 0; k < 4; ++k) {
                at(i)[k] = pcl[i][k];
            }
        }
        for (int b = 1; b <= nbr; ++b) {
            onbw[b] = false;
        }
        auto f = forest[iconfig];
        auto pr = props[iconfig];
        for (int b = 1; b <= nbr; ++b) {
            int d1 = int(f[b - 1][0]), d2 = int(f[b - 1][1]);
            if (d1 == 1 || d2 == 1 || d1 == 2 || d2 == 2) {
                break;
            }
            for (int k = 0; k < 4; ++k) {
                at(-b)[k] = at(d1)[k] + at(d2)[k];
            }
            FVal<T> prmass = pr[b - 1][0], prwidth = pr[b - 1][1];
            if (prwidth > 0.) {
                mass[b] = sqrt(mcatnlo_cluster_dot<T>(at(-b), at(-b)));
                if (fabs(mass[b] - prmass) < bwcutoff * prwidth) {
                    onbw[b] = true;
                    int sprop = int(f[b - 1][2]);
                    int idenpart = 0;
                    int daughters[2] = {d1, d2};
                    for (int d : daughters) {
                        if (d < 0) {
                            if (sprop == int(f[-d - 1][2])) {
                                idenpart = d;
                            }
                        } else if (d > 0) {
                            if (sprop == int(ext_pdg[d - 1])) {
                                idenpart = d;
                            }
                        }
                    }
                    if (idenpart > 0) {
                        onbw[b] = false;
                    } else if (idenpart < 0) {
                        if (fabs(mass[b] - prmass) > fabs(mass[-idenpart] - prmass)) {
                            onbw[b] = false;
                        } else {
                            onbw[-idenpart] = false;
                        }
                    }
                }
            }
        }
        int icl[2 * MAX + 2];
        auto icl_at = [&](int i) -> int& { return icl[i + MAX]; };
        for (int i = 1; i <= next; ++i) {
            icl_at(i) = 1 << (i - 1);
        }
        for (int b = 1; b <= nbr; ++b) {
            int d1 = int(f[b - 1][0]), d2 = int(f[b - 1][1]);
            icl_at(-b) = icl_at(d1) + icl_at(d2);
            if (onbw[b]) {
                bw_mask[nbw] = icl_at(-b);
                bw_pdg[nbw] = int(f[b - 1][2]);
                ++nbw;
            }
        }
    }
    // remove_confs_BW and the chosen branchings: a configuration stays valid
    // if it has the resonances and all branchings so far
    const int words = static_cast<int>(conf_sets.size());
    int valid[MCATNLO_CLUSTER_WORDS];
    for (int w = 0; w < words; ++w) {
        int first = w * MCATNLO_CLUSTER_BITS;
        int count = nconf - first;
        valid[w] = count >= MCATNLO_CLUSTER_BITS ? 0x7fffffff : (1 << count) - 1;
        for (int c = first; nbw > 0 && c < nconf && c < first + MCATNLO_CLUSTER_BITS;
             ++c) {
            for (int k = 0; k < nbw; ++k) {
                bool in_conf = false;
                for (int b = 1; b <= nbr; ++b) {
                    if (int(cl_list[c][b]) == bw_mask[k] &&
                        int(cl_pdg[c][0][b]) == bw_pdg[k]) {
                        in_conf = true;
                        break;
                    }
                }
                if (!in_conf) {
                    valid[w] &= ~(1 << (c - first));
                    break;
                }
            }
        }
    }
    FVal<T> cluster_scales[MAX + 1];
    int cluster_ij[MAX + 1];
    FVal<T> p_inter[MAX + 1][3][5];
    FVal<T> mt_2to2 = -1.;
    int win_id = 0;
    int nleft = next;
    for (int iclus = 1; iclus <= nbr; ++iclus) {
        // cluster_one_step
        int iwin = -1, jwin = -1;
        bool is_bw = false;
        FVal<T> min_scale = 99e99;
        for (int i = 3; i <= nleft; ++i) {
            for (int j = 1; j < i; ++j) {
                int id_ij = imap[i] + imap[j];
                bool allowed = false;
                for (int w = 0; w < words && !allowed; ++w) {
                    allowed = (valid[w] & int(conf_sets[w][id_ij])) != 0;
                }
                if (!allowed) {
                    continue;
                }
                FVal<T> scale;
                bool candidate_bw = false;
                if (j <= 2) {
                    scale = sqrt(mcatnlo_djb_clus<T>(pcl[i], lepton));
                    // the signs of the Fortran sign intrinsic, -0 included
                    if (copysign(1., pcl[i][3]) != copysign(1., pcl[j][3])) {
                        scale = scale * 1.000001;
                    }
                } else {
                    for (int k = 0; k < nbw; ++k) {
                        if (bw_mask[k] == id_ij) {
                            candidate_bw = true;
                            break;
                        }
                    }
                    FVal<T> psum[4];
                    for (int k = 0; k < 4; ++k) {
                        psum[k] = pcl[i][k] + pcl[j][k];
                    }
                    if (candidate_bw) {
                        scale =
                            sqrt(max(mcatnlo_cluster_dot<T>(psum, psum), FVal<T>(0.)));
                    } else {
                        int itype = mcatnlo_clustering_type(
                            int(cl_type[id_ij]), ptype[i], ptype[j]
                        );
                        if (itype == 1 || itype == 6 || itype == 2 || itype == 3 ||
                            itype == 7) {
                            scale = sqrt(
                                mcatnlo_dj_clus<T>(pcl[i], pcl[j], lepton, maxjetflavor)
                            );
                        } else if (itype == 4) {
                            scale =
                                sqrt(fabs(mcatnlo_cluster_dot<T>(pcl[j], psum))) / 2.;
                        } else if (itype == 5) {
                            scale =
                                sqrt(fabs(mcatnlo_cluster_dot<T>(pcl[i], psum))) / 2.;
                        } else {
                            scale = sqrt(
                                max(mcatnlo_cluster_dot<T>(psum, psum), FVal<T>(0.))
                            );
                        }
                    }
                }
                if (scale < min_scale) {
                    min_scale = scale;
                    iwin = i;
                    jwin = j;
                    win_id = id_ij;
                    is_bw = candidate_bw;
                }
            }
        }
        if (iwin < 0) {
            return 0.;
        }
        for (int w = 0; w < words; ++w) {
            valid[w] &= int(conf_sets[w][win_id]);
        }
        if (nleft == 4 && ((win_id & 1) != 0 || (win_id & 2) != 0)) {
            mt_2to2 = sqrt(mcatnlo_djb_clus<T>(pcl[7 - iwin], lepton));
        }
        // update_momenta
        for (int k = 0; k < 5; ++k) {
            p_inter[iclus][1][k] = pcl[iwin][k];
            p_inter[iclus][2][k] = pcl[jwin][k];
        }
        if (jwin <= 2) {
            FVal<T> pcmsp[4];
            for (int k = 0; k < 4; ++k) {
                pcl[jwin][k] = pcl[jwin][k] - pcl[iwin][k];
                pcmsp[k] = -pcl[jwin][k] - pcl[3 - jwin][k];
            }
            pcmsp[0] = -pcmsp[0];
            if ((pcl[jwin][4] > 0. || pcl[iwin][4] > 0.) &&
                !(pcl[jwin][4] > 0. && pcl[iwin][4] > 0.)) {
                pcl[jwin][4] = max(pcl[jwin][4], pcl[iwin][4]);
            } else {
                pcl[jwin][4] = 0.;
            }
            for (int k = 0; k < 5; ++k) {
                p_inter[iclus][0][k] = pcl[jwin][k];
            }
            if (pcmsp[0] * pcmsp[0] - pcmsp[1] * pcmsp[1] - pcmsp[2] * pcmsp[2] -
                    pcmsp[3] * pcmsp[3] >
                100.) {
                FVal<T> pb[4];
                mcatnlo_boostx<T>(pcl[jwin], pcmsp, pb);
                FVal<T> pz[4] = {1., 0., 0., 1.};
                auto rot = mcatnlo_constr<T>(pb, pz);
                FVal<T> moved[MAX + 1][5];
                for (int j = 1; j <= nleft; ++j) {
                    if (j == iwin) {
                        continue;
                    }
                    FVal<T> boosted[4], rotated[4];
                    mcatnlo_boostx<T>(pcl[j], pcmsp, boosted);
                    mcatnlo_rotate<T>(boosted, rot, rotated);
                    int target = j < iwin ? j : j - 1;
                    for (int k = 0; k < 4; ++k) {
                        moved[target][k] = rotated[k];
                    }
                    moved[target][4] = pcl[j][4];
                }
                for (int j = 1; j < nleft; ++j) {
                    for (int k = 0; k < 5; ++k) {
                        pcl[j][k] = moved[j][k];
                    }
                }
            } else {
                for (int i = iwin; i < nleft; ++i) {
                    for (int k = 0; k < 5; ++k) {
                        pcl[i][k] = pcl[i + 1][k];
                    }
                }
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                pcl[jwin][k] = pcl[iwin][k] + pcl[jwin][k];
            }
            if (is_bw) {
                pcl[jwin][4] = sqrt(mcatnlo_cluster_dot<T>(pcl[jwin], pcl[jwin]));
            } else {
                pcl[jwin][4] = max(pcl[jwin][4], pcl[iwin][4]);
            }
            for (int i = iwin; i < nleft; ++i) {
                for (int k = 0; k < 5; ++k) {
                    pcl[i][k] = pcl[i + 1][k];
                }
            }
            for (int k = 0; k < 5; ++k) {
                p_inter[iclus][0][k] = pcl[jwin][k];
            }
        }
        ptype[jwin] = int(cl_type[win_id]);
        for (int i = iwin; i < nleft; ++i) {
            ptype[i] = ptype[i + 1];
        }
        // update_imap
        imap[jwin] = win_id;
        for (int i = iwin; i < nleft; ++i) {
            imap[i] = imap[i + 1];
        }
        cluster_scales[iclus] = min_scale;
        cluster_ij[iclus] = win_id;
        --nleft;
    }
    // set_cluster_conf
    int conf = -1;
    if ((valid[iconfig / MCATNLO_CLUSTER_BITS] >> (iconfig % MCATNLO_CLUSTER_BITS)) &
        1) {
        conf = iconfig;
    }
    for (int w = 0; w < words && conf < 0; ++w) {
        for (int k = 0; k < MCATNLO_CLUSTER_BITS && valid[w] != 0; ++k) {
            if ((valid[w] >> k) & 1) {
                conf = w * MCATNLO_CLUSTER_BITS + k;
                break;
            }
        }
    }
    if (conf < 0) {
        return 0.;
    }
    if (nbr == 0 || !((win_id & 1) != 0 || (win_id & 2) != 0)) {
        cluster_scales[0] = sqrt(mcatnlo_djb_clus<T>(pcl[3], lepton));
    } else {
        cluster_scales[0] = mt_2to2;
    }
    for (int k = 0; k < 5; ++k) {
        p_inter[0][0][k] = pcl[3][k];
        p_inter[0][1][k] = pcl[1][k];
        p_inter[0][2][k] = pcl[2][k];
    }
    // link_clustering_to_iforest
    int iord[MAX + 1];
    iord[0] = 0;
    for (int i = 1; i <= nbr; ++i) {
        iord[i] = 0;
        for (int b = 1; b <= 2 * nbr; ++b) {
            if (cluster_ij[i] == int(cl_list[conf][b])) {
                iord[i] = b;
                break;
            }
        }
    }
    // the PDG codes, colors and masses of the configuration, and of the 2->1
    // process at position 0 (set_cluster_pdg_2_1_process)
    int cp[3][2 * MAX + 1], cc[3][2 * MAX + 1];
    FVal<T> cm[3][2 * MAX + 1];
    for (int k = 0; k < 3; ++k) {
        for (int b = 0; b <= 2 * nbr; ++b) {
            cp[k][b] = int(cl_pdg[conf][k][b]);
            cc[k][b] = int(cl_color[conf][k][b]);
            cm[k][b] = cl_mass[conf][k][b];
        }
    }
    auto set_entry = [&](int k, int pdg, int color, FVal<T> mass) {
        cp[k][0] = pdg;
        cc[k][0] = color;
        cm[k][0] = mass;
    };
    set_entry(1, int(ext_pdg[0]), int(ext_color[0]), FVal<T>(ext_mass[0]));
    set_entry(2, int(ext_pdg[1]), int(ext_color[1]), FVal<T>(ext_mass[1]));
    set_entry(0, 0, 1, 0.);
    if (nbr == 0) {
        set_entry(0, int(ext_pdg[2]), int(ext_color[2]), FVal<T>(ext_mass[2]));
    } else {
        for (int i = 1; i <= nbr; ++i) {
            int cij = cluster_ij[i];
            if ((cij & 1) != 0) {
                set_entry(1, cp[0][iord[i]], cc[0][iord[i]], cm[0][iord[i]]);
            }
            if ((cij & 2) != 0) {
                set_entry(2, cp[0][iord[i]], cc[0][iord[i]], cm[0][iord[i]]);
            }
        }
        int cij = cluster_ij[nbr];
        if ((cij & 1) != 0 || (cij & 2) != 0) {
            int b = iord[nbr] > nbr ? iord[nbr] - nbr : nbr + iord[nbr];
            set_entry(0, cp[2][b], cc[2][b], cm[2][b]);
        } else {
            set_entry(0, cp[0][iord[nbr]], cc[0][iord[nbr]], cm[0][iord[nbr]]);
        }
    }
    int qmask0 = 0;
    for (int k = 0; k < 3; ++k) {
        int a = cc[k][0] < 0 ? -cc[k][0] : cc[k][0];
        if (a > 1) {
            qmask0 |= 1 << k;
        }
    }
    // update_cluster_scales
    int qcd_count[MAX + 1];
    for (int i = 0; i <= nbr; ++i) {
        int mask = i == 0 ? qmask0 : int(qcd_mask[conf][iord[i]]);
        qcd_count[i] = mcatnlo_cluster_popcount(mask);
        if (qcd_count[i] == 2) {
            int legs[2], n_legs = 0;
            for (int j = 0; j < 3; ++j) {
                if ((mask >> j) & 1) {
                    legs[n_legs++] = j;
                }
            }
            cluster_scales[i] = sqrt(
                2. *
                fabs(mcatnlo_cluster_dot<T>(p_inter[i][legs[0]], p_inter[i][legs[1]]))
            );
        }
    }
    if (nbr > 0) {
        int cij = cluster_ij[nbr];
        if (qcd_count[nbr] == 3 && !((cij & 1) != 0 || (cij & 2) != 0) &&
            qcd_count[0] == 3) {
            cluster_scales[nbr] = pow(
                mcatnlo_djb_clus<T>(p_inter[nbr][1], lepton) *
                    mcatnlo_djb_clus<T>(p_inter[nbr][2], lepton),
                0.25
            );
            cluster_scales[0] = cluster_scales[nbr];
        }
    }
    // matching_particles
    int need_matching[MAX + 1];
    auto matching_done = [&]() {
        int sum = 0;
        for (int l = 3; l <= next; ++l) {
            sum += need_matching[l];
        }
        return sum > -80;
    };
    for (int i = 3; i <= next; ++i) {
        int color = int(ext_color[i - 1]);
        FVal<T> mass = ext_mass[i - 1];
        int a = color < 0 ? -color : color;
        if (color == 1) {
            need_matching[i] = 0;
        } else if (a == 3) {
            need_matching[i] = mass != 0. ? -1 : -99;
        } else {
            need_matching[i] = mass != 0. ? -1 : 1;
        }
    }
    if (!matching_done()) {
        for (int ii = 1; ii <= nbr + 1; ++ii) {
            int i = ii % (nbr + 1);
            int cij = i != 0 ? cluster_ij[i] : (1 << (next + 1)) - 1;
            bool s_chan = !((cij & 1) != 0 || (cij & 2) != 0);
            int imo = cp[0][iord[i]], id1 = cp[1][iord[i]], id2 = cp[2][iord[i]];
            FVal<T> mass_mo = cm[0][iord[i]], mass_1 = cm[1][iord[i]];
            auto mark = [&](int value) {
                for (int k = 3; k <= next; ++k) {
                    if (((cij >> (k - 1)) & 1) && need_matching[k] == -99) {
                        need_matching[k] = value;
                    }
                }
            };
            bool done = false;
            if (s_chan || (mass_mo == 0. && mass_1 == 0.)) {
                for (int j = 3; j <= next && !done; ++j) {
                    if (!((cij >> (j - 1)) & 1)) {
                        continue;
                    }
                    if (need_matching[j] != 0 && need_matching[j] != -1) {
                        continue;
                    }
                    mark(-1);
                    done = matching_done();
                }
                if (done) {
                    break;
                }
                if (s_chan) {
                    if (imo == 21 &&
                        mcatnlo_ir_cluster(
                            imo, id1, id2, mass_mo, true, maxjetflavor
                        )) {
                        mark(1);
                    }
                } else {
                    mark(1);
                }
            } else {
                mark(-1);
            }
            if (matching_done()) {
                break;
            }
        }
    }
    // Reweighting with for_mcatnlo_scale (no Sudakov factors)
    int nqcd = 0, ncentral = 0;
    FVal<T> hard = 0., prev = -1.;
    FVal<T> ren[MAX + 1];
    ren[0] = 1.;
    auto start_vertex = [&](int iclus) {
        int cij = cluster_ij[iclus];
        int pc = mcatnlo_cluster_popcount(cij);
        // first is -1 (no clustering skipped), so three clustered externals
        // are never a starting vertex
        if (pc > 2) {
            return false;
        }
        int nn = 0;
        for (int i = 3; i <= next; ++i) {
            if (((cij >> (i - 1)) & 1) && need_matching[i] == 1) {
                ++nn;
            }
        }
        if (nn < pc - 1) {
            return false;
        }
        bool final_state = !((cij & 1) != 0 || (cij & 2) != 0);
        return mcatnlo_ir_cluster(
            cp[0][iord[iclus]],
            cp[1][iord[iclus]],
            cp[2][iord[iclus]],
            cm[0][iord[iclus]],
            final_state,
            maxjetflavor
        );
    };
    for (int i = 1; i <= nbr; ++i) {
        if (qcd_count[i] == 3) {
            if (cluster_scales[i] > hard) {
                hard = cluster_scales[i];
                ncentral = -1;
                ren[0] = hard;
            }
            if (nqcd == 0) {
                if (start_vertex(i)) {
                    ++nqcd;
                    ren[nqcd] = cluster_scales[i];
                    prev = cluster_scales[i];
                }
            } else {
                ++nqcd;
                ren[nqcd] = hard;
                if (hard > prev) {
                    prev = hard;
                }
            }
        } else if (qcd_count[i] == 2) {
            if (cluster_scales[i] > hard) {
                hard = cluster_scales[i];
                if (ncentral >= 0) {
                    ren[0] = ren[0] * hard;
                    ++ncentral;
                } else if (ncentral == -1) {
                    ren[0] = hard;
                    ncentral = 1;
                }
            }
            if (nqcd > 0 && hard > prev) {
                prev = hard;
            }
        }
    }
    if (qcd_count[0] == 3) {
        if (cluster_scales[0] > hard) {
            hard = cluster_scales[0];
            ren[0] = hard;
            ncentral = 1;
        }
    } else if (qcd_count[0] == 2) {
        if (cluster_scales[0] > hard) {
            hard = cluster_scales[0];
            if (ncentral >= 0) {
                ren[0] = ren[0] * hard;
                ++ncentral;
            } else if (ncentral == -1) {
                ren[0] = hard;
                ncentral = 1;
            }
        }
    }
    if (ncentral > 1) {
        ren[0] = pow(ren[0], 1. / ncentral);
    } else if (ncentral == 0) {
        ren[0] = max(hard, cluster_scales[0]);
    }
    FVal<T> result = ren[0];
    for (int k = 1; k <= nqcd; ++k) {
        result = min(result, ren[k]);
    }
    return result;
}

// The shower scales of the S events of MC@NLO with PYTHIA8 and HERWIG7
// (compute_shower_scale_nbody of scale_module.f90 for scalar_S_scales): the
// reference scale of mcatnlo_reference_scale, the ends of the damping of
// get_scaleminmax raised to scaleMCcut = 3 and the hard scale drawn between
// them with damping_inv from the random number r. options: lepton collider
// (1 or 0), maxjetflavor, bwcutoff, shower_scale_factor and the collider
// energy.
template <typename T>
KERNELSPEC void kernel_mcatnlo_shower_scale(
    FIn<T, 2> p,
    IIn<T, 0> channel,
    FIn<T, 0> r,
    IIn<T, 2> cl_list,
    IIn<T, 3> cl_pdg,
    IIn<T, 3> cl_color,
    FIn<T, 3> cl_mass,
    IIn<T, 2> qcd_mask,
    IIn<T, 1> cl_type,
    IIn<T, 2> conf_sets,
    IIn<T, 3> forest,
    FIn<T, 3> props,
    IIn<T, 1> ext_pdg,
    IIn<T, 1> ext_color,
    FIn<T, 1> ext_mass,
    IIn<T, 1> ext_type,
    FIn<T, 1> options,
    FOut<T, 0> reference_out,
    FOut<T, 0> scale_min_out,
    FOut<T, 0> scale_max_out,
    FOut<T, 0> scale_hard_out
) {
    constexpr double frac_low = 0.1, frac_upp = 1.0, scale_cut = 3.;
    FVal<T> reference = mcatnlo_reference_scale<T>(
        p,
        static_cast<int>(int(channel)),
        cl_list,
        cl_pdg,
        cl_color,
        cl_mass,
        qcd_mask,
        cl_type,
        conf_sets,
        forest,
        props,
        ext_pdg,
        ext_color,
        ext_mass,
        ext_type,
        FVal<T>(options[0]) != 0.,
        static_cast<int>(FVal<T>(options[1])),
        options[2],
        FVal<T>(options[5]) != 0.
    );
    FVal<T> factor = options[3], energy = options[4];
    // get_scaleminmax (scaleMClow = 0, scaleMCdelta = 3)
    FVal<T> smin = max(FVal<T>(factor * frac_low * reference), FVal<T>(0.));
    FVal<T> smax =
        max(FVal<T>(factor * frac_upp * reference), FVal<T>(smin + scale_cut));
    smax = min(smax, energy);
    smin = min(smin, smax);
    // compute_shower_scale_nbody
    smin = max(smin, FVal<T>(scale_cut));
    smax = max(smax, FVal<T>(smin + scale_cut));
    FVal<T> x = r;
    FVal<T> damped = sqrt(x) / (sqrt(x) + sqrt(1. - x));
    reference_out = reference;
    scale_min_out = smin;
    scale_max_out = smax;
    scale_hard_out = smin + damped * (smax - smin);
}

// The bound on the starting scale of the shower of the dipole of an emitter
// e with its color partner k in the Born of an S event, of
// pythia8_starting_scales (mcatnlo_delta_scales.f90, the FSR pT bound of
// PYTHIA8, none for ISR) or herwig7_starting_scales (herwig7_scales.f90, the
// pT bound of the angular-ordered shower), without the hard scale.
template <typename T>
KERNELSPEC FVal<T> mcatnlo_dipole_bound(
    const FVal<T>* pe,
    const FVal<T>* pk,
    FVal<T> me,
    FVal<T> mk,
    bool e_final,
    bool k_final,
    bool herwig
) {
    auto dot = [](const FVal<T>* a, const FVal<T>* b) {
        return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    };
    FVal<T> total[4];
    for (int i = 0; i < 4; ++i) {
        total[i] = pe[i] + pk[i];
    }
    if (!herwig) {
        if (!e_final) {
            return 1e300;
        }
        FVal<T> mdip = sqrt(max(dot(total, total), FVal<T>(0.)));
        FVal<T> bound2 = (mdip - mk - me) * (mdip - mk + me);
        return 0.5 * sqrt(max(bound2, FVal<T>(0.)));
    }
    FVal<T> me2 = me * me, mk2 = mk * mk;
    FVal<T> a = 2. * max(dot(pe, pk), FVal<T>(0.));
    if (!e_final) {
        return sqrt(a);
    }
    a = a + me2;
    if (k_final) {
        FVal<T> threshold = (me + mk) * (me + mk);
        FVal<T> q2 = max(dot(total, total), threshold);
        FVal<T> lambda = sqrt(max(q2 - threshold, FVal<T>(0.))) *
            sqrt(max(q2 - (me - mk) * (me - mk), FVal<T>(0.)));
        a = 0.5 * (q2 + me2 - mk2 + lambda);
    }
    if (!(a > me2)) {
        return 0.;
    }
    // pT^2 = (1 - z)^2 (z^2 a - m^2) at its maximum, 1 - z rationalized
    FVal<T> root = sqrt(1. + 8. * me2 / a);
    FVal<T> z = (1. + root) / 4.;
    FVal<T> one_minus_z = 2. * ((a - me2) / a) / (3. + root);
    return sqrt(a * z * one_minus_z * one_minus_z * one_minus_z);
}

// The shower scale of the H event of an FKS configuration as sigintF of
// driver_mintMC.f sets emsca_H without MC@NLO-Delta: the larger of the scale
// of the pair of i and j of compute_shower_scale_n1body (scale_module.f90)
// with the colors of the H event (fill_icolor_H) and, where the Born gives S
// events, the starting scale of the dipole of the mother with its partner of
// determine_partner in the Born flow (compute_shower_scale_nbody).
template <typename T>
KERNELSPEC void kernel_mcatnlo_h_event_scale(
    FIn<T, 2> p,
    FIn<T, 2> p_born,
    IIn<T, 0> index,
    IIn<T, 0> color_flow,
    FIn<T, 0> born_gate,
    FIn<T, 0> scale_hard,
    FIn<T, 0> reference,
    FIn<T, 0> r,
    IIn<T, 1> fks_i,
    IIn<T, 1> fks_j,
    IIn<T, 3> event_colors,
    IIn<T, 3> born_colors,
    FIn<T, 1> born_masses,
    FIn<T, 1> options,
    FOut<T, 0> scale_out,
    IOut<T, 0> side_out,
    IOut<T, 0> partner_out
) {
    constexpr double scale_cut = 3.;
    const int n1 = static_cast<int>(p.size());
    const int n = n1 - 1;
    int config = int(index);
    int i = int(fks_i[config]), j = int(fks_j[config]);
    // a flow of the table also where the Born has none
    int flow = int(color_flow);
    if (flow < 0 || flow >= static_cast<int>(born_colors.size())) {
        flow = 0;
    }
    FVal<T> random = r;
    int side = random >= 0.5 ? 1 : 0;
    bool first = 2. * random - side < 0.5;
    bool herwig = FVal<T>(options[0]) != 0.;
    FVal<T> factor = options[1], energy = options[2];

    // the color partners of compute_shower_scale_n1body (valid_dipole of
    // init_process_module_n1body_flow): legs sharing a color line
    auto h_color = [&](int leg, int k) {
        return int(event_colors[config][2 * flow + side][2 * leg + k]);
    };
    auto connected = [&](int a, int b) {
        if (a == b) {
            return false;
        }
        for (int s = 0; s < 2; ++s) {
            int ca = h_color(a, s);
            if (ca == 0) {
                continue;
            }
            for (int t = 0; t < 2; ++t) {
                int cb = h_color(b, t);
                if (cb != 0 && (ca < 0 ? -ca : ca) == (cb < 0 ? -cb : cb)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto dipole = [&](int a, int b) {
        FVal<T> total[4];
        for (int k = 0; k < 4; ++k) {
            total[k] = FVal<T>(p[a][k]) + FVal<T>(p[b][k]);
        }
        FVal<T> square = total[0] * total[0] - total[1] * total[1] -
            total[2] * total[2] - total[3] * total[3];
        return min(sqrt(max(square, FVal<T>(0.))), FVal<T>(reference));
    };
    FVal<T> ref;
    if (connected(i, j)) {
        ref = dipole(i, j);
    } else {
        ref = 99e99;
        for (int a = 0; a < n1; ++a) {
            if (connected(i, a)) {
                ref = min(ref, dipole(a, i));
            }
            if (connected(j, a) && !connected(i, a)) {
                ref = min(ref, dipole(a, j));
            }
        }
    }
    // get_scaleminmax, scaleMClow = 0, scaleMCdelta = 3, then scaleMCcut
    FVal<T> smin = max(FVal<T>(factor * 0.1 * ref), FVal<T>(0.));
    FVal<T> smax = max(FVal<T>(factor * ref), FVal<T>(smin + 3.));
    smax = min(smax, energy);
    FVal<T> scale = max(smax, FVal<T>(scale_cut));

    // the partner of the mother (the Born leg of j) in the Born flow, as
    // determine_partner draws it
    int partner = -1;
    if (FVal<T>(born_gate) != 0.) {
        auto b_color = [&](int leg, int k) { return int(born_colors[flow][leg][k]); };
        int partners[2], count = 0;
        for (int a = 0; a < n; ++a) {
            if (a == j) {
                continue;
            }
            bool shared = false;
            for (int s = 0; s < 2; ++s) {
                int ca = b_color(a, s);
                if (ca == 0) {
                    continue;
                }
                for (int t = 0; t < 2; ++t) {
                    int cb = b_color(j, t);
                    shared = shared ||
                        (cb != 0 && (ca < 0 ? -ca : ca) == (cb < 0 ? -cb : cb));
                }
            }
            if (shared) {
                if (count < 2) {
                    partners[count] = a;
                }
                ++count;
            }
        }
        if (count == 1 || count == 2) {
            partner = count == 1 || first ? partners[0] : partners[1];
            FVal<T> pe[4], pk[4];
            for (int k = 0; k < 4; ++k) {
                pe[k] = p_born[j][k];
                pk[k] = p_born[partner][k];
            }
            FVal<T> bound = mcatnlo_dipole_bound<T>(
                pe,
                pk,
                FVal<T>(born_masses[j]),
                FVal<T>(born_masses[partner]),
                j >= 2,
                partner >= 2,
                herwig
            );
            scale = max(scale, min(FVal<T>(scale_hard), bound));
        }
    }
    scale_out = scale;
    side_out = side;
    partner_out = partner;
}

} // namespace kernels
} // namespace madspace
