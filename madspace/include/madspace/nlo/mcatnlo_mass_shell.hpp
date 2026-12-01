#pragma once

#include <variant>
#include <vector>

#include "madspace/nlo/fks_mapping.hpp"
#include "madspace/phasespace/base.hpp"
#include "madspace/phasespace/phasespace.hpp"

namespace madspace {

/**
 * The events of MC@NLO on the masses of the shower, as put_on_MC_mshell of
 * add_write_info.f of MadFKS [2] writes them. MadFKS regenerates the picked
 * event at its random numbers with the masses of the generation of its
 * flavors (MCmasses_<shower>.inc, the masses of MadGraph for the particles
 * that are massive there), then puts the radiated pair of an H event and the
 * incoming partons on their masses.
 *
 * The masses of an event follow from its kind and flavors, so the events fall
 * into mass sets, each with a mapping of fixed masses that regenerates its
 * events: per flavor of the Born of an S event the Born mapping of the channel
 * with the masses of the shower (generate_born_event, incoming partons
 * massless), per FKS configuration and real flavor of an H event an
 * @ref FKSMapping of the Born mapping with the masses of the shower, whose
 * emitter j has the mass @f$m_i + m_j@f$ of the shower for a final-state
 * emitter and zero for an incoming one, and a massless i (generate_momenta).
 * Each row runs through the mapping of its set at its random numbers, then
 * the kernel `mcatnlo_mass_shell` does the rest of put_on_MC_mshell:
 * put_on_MC_mshell_Hevout (the pair on @f$m_i@f$ and @f$m_j@f$ at fixed
 * @f$p_i + p_j@f$), put_on_MC_mshell_Hevin (i on its mass at fixed
 * three-momentum in the frame of the real emission, @f$\hat s@f$ raised) and
 * put_on_MC_mshell_in (getxmss_madfks, the incoming partons on their masses,
 * one lowered once where they would travel in the same direction). Where a
 * step fails, as the check of the energy against the sum of the masses of
 * the generation, the event and the masses of MadGraph stay, as in MadFKS.
 * The weights, scales and colors of the events are those of MadGraph.
 *
 * `batch` is the leading batch dimension, `d` the number of random numbers of
 * the channel and `m` the number of particles of the real emission.
 *
 * **Arguments**
 * - `random` – `float`, shape `(batch, d)` – the random numbers of the point.
 * - `event_type` – `int`, shape `(batch,)` – 0 for an S event, 1 + c for the
 *   H event of configuration c.
 * - `event_flavor` – `int`, shape `(batch,)` – the flavor of the Born of an S
 *   event, the real flavor of an H event.
 * - `momenta` – `float`, shape `(batch, m, 4)` – the event of MadGraph in
 *   the lab frame, a zero slot last for an S event.
 * - `born_x1`, `born_x2` – `float`, shape `(batch,)` – the momentum
 *   fractions of the Born, for the check of the energy.
 *
 * **Returns**
 * - `momenta` – `float`, shape `(batch, m, 4)` – the event on the masses of
 *   the shower or that of MadGraph.
 * - `masses` – `float`, shape `(batch, m)` – the masses of the event.
 * - `status` – `int`, shape `(batch,)` – 0 on the masses of the shower, 1 the
 *   event of MadGraph, 2 on the masses of the shower in its c.m. frame (an
 *   incoming parton with more energy than its beam after the boost, as
 *   MadFKS writes it).
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 */
class MCatNLOMassShell : public FunctionGenerator {
public:
    /// The mapping of a mass set: a Born mapping for S events, an
    /// @ref FKSMapping for H events (the empty alternative, which the Python
    /// bindings need, is not one).
    using SetMapping = std::variant<std::monostate, PhaseSpaceMapping, FKSMapping>;

    /**
     * @param mappings     Per mass set the mapping that regenerates its events.
     * @param mc_masses    Per mass set the masses of the event on the shell of
     *                     the shower (xmcmass of put_on_MC_mshell: the
     *                     incoming partons, i and j included), `m` each, the
     *                     slot of i of an S event last.
     * @param mg_masses    Per mass set the masses of MadGraph, the same way.
     * @param s_sets       Per flavor of the Born the mass set of its S event.
     * @param h_sets       Per FKS configuration and real flavor the mass set
     *                     of its H event, -1 beyond its flavors.
     * @param random_dim   The number of random numbers of the channel.
     * @param beam_energy1 The energy of beam 1.
     * @param beam_energy2 The energy of beam 2.
     * @throws std::invalid_argument if the tables do not fit together, a
     *         mapping is missing or has another number of particles or random
     *         numbers, a set is out of range or the process is not two to n.
     */
    MCatNLOMassShell(
        const std::vector<SetMapping>& mappings,
        const nested_vector2<double>& mc_masses,
        const nested_vector2<double>& mg_masses,
        const std::vector<me_int_t>& s_sets,
        const nested_vector2<me_int_t>& h_sets,
        std::size_t random_dim,
        double beam_energy1,
        double beam_energy2
    );
    /// Number of mass sets.
    std::size_t set_count() const { return _mappings.size(); }
    /// Number of particles of the real emission.
    std::size_t particle_count() const { return _particle_count; }
    /// Per mass set 0 for S events, 1 for H events with a final-state emitter,
    /// 2 with an incoming one.
    const std::vector<me_int_t>& kinds() const { return _kinds; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<SetMapping> _mappings;
    nested_vector2<double> _mc_masses, _mg_masses;
    std::vector<me_int_t> _set_table, _type_offsets;
    std::vector<me_int_t> _kinds, _fks_i, _fks_j;
    std::vector<double> _emsum;
    std::size_t _particle_count, _random_dim;
    double _beam_energy1, _beam_energy2;
};

} // namespace madspace
