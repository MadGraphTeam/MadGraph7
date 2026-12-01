#include "madspace/nlo/mcatnlo_mass_shell.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "madspace/util.hpp"

using namespace madspace;

namespace {

const std::string WHO = "MCatNLOMassShell";

std::size_t mapping_particles(const MCatNLOMassShell::SetMapping& mapping) {
    return std::visit(
        Overloaded{
            [](std::monostate) -> std::size_t {
                throw std::invalid_argument(WHO + ": a mass set without a mapping");
            },
            [](const PhaseSpaceMapping& born) {
                return born.external_masses().size() + 1;
            },
            [](const FKSMapping& real) { return real.particle_count(); },
        },
        mapping
    );
}

std::size_t mapping_randoms(const MCatNLOMassShell::SetMapping& mapping) {
    return std::visit(
        Overloaded{
            [](std::monostate) -> std::size_t { return 0; },
            [](const PhaseSpaceMapping& born) { return born.random_dim() + 3; },
            [](const FKSMapping& real) { return real.random_dim(); },
        },
        mapping
    );
}

} // namespace

MCatNLOMassShell::MCatNLOMassShell(
    const std::vector<SetMapping>& mappings,
    const nested_vector2<double>& mc_masses,
    const nested_vector2<double>& mg_masses,
    const std::vector<me_int_t>& s_sets,
    const nested_vector2<me_int_t>& h_sets,
    std::size_t random_dim,
    double beam_energy1,
    double beam_energy2
) :
    FunctionGenerator(
        "MCatNLOMassShell",
        [&] {
            if (mappings.empty()) {
                throw std::invalid_argument(WHO + ": no mass sets");
            }
            int m = static_cast<int>(mapping_particles(mappings.front()));
            return NamedVector<Type>{
                {"random", batch_float_array(static_cast<int>(random_dim))},
                {"event_type", batch_int},
                {"event_flavor", batch_int},
                {"momenta", batch_four_vec_array(m)},
                {"born_x1", batch_float},
                {"born_x2", batch_float},
            };
        }(),
        [&] {
            int m = static_cast<int>(mapping_particles(mappings.front()));
            return NamedVector<Type>{
                {"momenta", batch_four_vec_array(m)},
                {"masses", batch_float_array(m)},
                {"status", batch_int},
            };
        }()
    ),
    _mappings(mappings),
    _mc_masses(mc_masses),
    _mg_masses(mg_masses),
    _particle_count(mapping_particles(mappings.front())),
    _random_dim(random_dim),
    _beam_energy1(beam_energy1),
    _beam_energy2(beam_energy2) {
    std::size_t count = mappings.size();
    if (mc_masses.size() != count || mg_masses.size() != count) {
        throw std::invalid_argument(WHO + ": one row of masses per mass set");
    }
    if (_particle_count > 16) {
        throw std::invalid_argument(WHO + ": at most 16 particles");
    }
    for (std::size_t k = 0; k < count; ++k) {
        const auto& mapping = mappings.at(k);
        if (mapping_particles(mapping) != _particle_count ||
            mapping_randoms(mapping) != random_dim) {
            throw std::invalid_argument(
                std::format(
                    "{}: mass set {} has another number of particles or random "
                    "numbers",
                    WHO,
                    k
                )
            );
        }
        if (mc_masses.at(k).size() != _particle_count ||
            mg_masses.at(k).size() != _particle_count) {
            throw std::invalid_argument(
                std::format("{}: mass set {} needs {} masses", WHO, k, _particle_count)
            );
        }
        std::visit(
            Overloaded{
                [](std::monostate) {},
                [&](const PhaseSpaceMapping& born) {
                    auto masses = born.external_masses();
                    if (masses.size() < 3) {
                        throw std::invalid_argument(WHO + ": a two to n process");
                    }
                    double sum = 0.;
                    for (std::size_t a = 2; a < masses.size(); ++a) {
                        sum += masses.at(a);
                    }
                    _kinds.push_back(0);
                    _fks_i.push_back(-1);
                    _fks_j.push_back(-1);
                    _emsum.push_back(sum);
                },
                [&](const FKSMapping& real) {
                    auto masses = real.born().external_masses();
                    if (masses.size() < 3) {
                        throw std::invalid_argument(WHO + ": a two to n process");
                    }
                    // i is massless, j carries the mass of the pair
                    double sum = 0.;
                    for (std::size_t a = 2; a < masses.size(); ++a) {
                        sum += masses.at(a);
                    }
                    _kinds.push_back(real.j_fks() < 2 ? 2 : 1);
                    _fks_i.push_back(static_cast<me_int_t>(real.i_fks()));
                    _fks_j.push_back(static_cast<me_int_t>(real.j_fks()));
                    _emsum.push_back(sum);
                },
            },
            mapping
        );
    }
    // the set of a row at type_offsets[event_type] + event_flavor
    std::size_t flavors = s_sets.size();
    for (const auto& sets : h_sets) {
        flavors = std::max(flavors, sets.size());
    }
    auto check = [&](me_int_t set, me_int_t kind) {
        if (set < -1 || set >= static_cast<me_int_t>(count) ||
            (set >= 0 && (_kinds.at(set) == 0) != (kind == 0))) {
            throw std::invalid_argument(
                std::format("{}: mass set {} is not one of its kind", WHO, set)
            );
        }
    };
    for (std::size_t t = 0; t <= h_sets.size(); ++t) {
        _type_offsets.push_back(static_cast<me_int_t>(t * flavors));
        for (std::size_t f = 0; f < flavors; ++f) {
            me_int_t set = -1;
            if (t == 0 && f < s_sets.size()) {
                set = s_sets.at(f);
                check(set, 0);
            } else if (t > 0 && f < h_sets.at(t - 1).size()) {
                set = h_sets.at(t - 1).at(f);
                check(set, 1);
            }
            _set_table.push_back(set);
        }
    }
}

NamedVector<Value> MCatNLOMassShell::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value random = args.at("random");
    Value batch_size = fb.batch_size({random});
    int m = static_cast<int>(_particle_count);
    std::size_t count = _mappings.size();
    // the mass set of each row, shifted by one so that sub-batch 0 holds the
    // rows without one
    Value offset = fb.gather_int(args.at("event_type"), _type_offsets);
    Value set = fb.gather_int(fb.add_int(offset, args.at("event_flavor")), _set_table);
    Value shifted = fb.add_int(set, fb.full({static_cast<me_int_t>(1), batch_size}));
    ValueVec split = fb.batch_split_by_index(shifted, static_cast<me_int_t>(count + 1));
    ValueVec momenta_parts, weight_parts;
    {
        Value rows = split.at(0);
        Value size = fb.batch_size({fb.batch_gather(rows, random)});
        momenta_parts.push_back(fb.full({0., size, static_cast<me_int_t>(m), 4}));
        momenta_parts.push_back(rows);
        weight_parts.push_back(fb.full({0., size}));
        weight_parts.push_back(rows);
    }
    for (std::size_t k = 0; k < count; ++k) {
        Value rows = split.at(k + 1);
        Value r = fb.batch_gather(rows, random);
        Value momenta, weight;
        std::visit(
            Overloaded{
                [](std::monostate) {},
                [&](const PhaseSpaceMapping& born) {
                    // the Born at the random numbers of the Born, a zero slot
                    // for i last
                    ValueVec columns = fb.unstack(r);
                    Value born_random = fb.stack(
                        ValueVec(columns.begin(), columns.begin() + born.random_dim())
                    );
                    auto out = born.build_forward(fb, {{"random", born_random}}, {});
                    ValueVec particles = fb.unstack(out.at("momenta"));
                    particles.push_back(
                        fb.full({0., fb.batch_size({r}), static_cast<me_int_t>(4)})
                    );
                    momenta = fb.stack(particles);
                    weight = out.at("det");
                },
                [&](const FKSMapping& real) {
                    auto out = real.build_forward(fb, {{"random", r}}, {});
                    momenta = out.at("momenta");
                    weight = out.at("det");
                },
            },
            _mappings.at(k)
        );
        momenta_parts.push_back(momenta);
        momenta_parts.push_back(rows);
        weight_parts.push_back(weight);
        weight_parts.push_back(rows);
    }
    Value regenerated = fb.batch_merge_by_index(momenta_parts);
    Value generated = fb.batch_merge_by_index(weight_parts);

    // sqrt(2 min(p1.p2)) of the event and the Born of MadGraph, with massless
    // incoming partons
    Value s_event = fb.square(fb.obs_sqrt_s(args.at("momenta")));
    Value s_born = fb.mul(
        fb.mul(args.at("born_x1"), args.at("born_x2")),
        fb.full({4. * _beam_energy1 * _beam_energy2, batch_size})
    );
    Value ecm = fb.sqrt(fb.min(s_event, s_born));
    auto [momenta, masses, status] = fb.mcatnlo_mass_shell(
        regenerated,
        generated,
        args.at("momenta"),
        ecm,
        set,
        _kinds,
        _fks_i,
        _fks_j,
        _emsum,
        Value(_mc_masses),
        Value(_mg_masses),
        std::vector<double>{_beam_energy1, _beam_energy2}
    );
    return {{"momenta", momenta}, {"masses", masses}, {"status", status}};
}
