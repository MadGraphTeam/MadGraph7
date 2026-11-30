#include "madspace/nlo/mcatnlo_delta.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

using namespace madspace;

namespace {

// the Sudakov types and flavors of the tables
constexpr std::size_t sudakov_types = 4, sudakov_flavors = 7;
// the largest number of Born particles of the kernels
constexpr std::size_t max_particles = 15;

// tables of two and three indices as constants, first index fastest as those
// of nested vectors
template <typename T>
Value table2(const nested_vector2<T>& values) {
    std::size_t a = values.size(), b = values.at(0).size();
    std::vector<T> flat(a * b);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < b; ++j) {
            flat.at(i + a * j) = values.at(i).at(j);
        }
    }
    return Value(flat, {static_cast<int>(a), static_cast<int>(b)});
}

template <typename T>
Value table3(const nested_vector3<T>& values) {
    std::size_t a = values.size(), b = values.at(0).size();
    std::size_t c = values.at(0).at(0).size();
    std::vector<T> flat(a * b * c);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < b; ++j) {
            for (std::size_t k = 0; k < c; ++k) {
                flat.at(i + a * (j + b * k)) = values.at(i).at(j).at(k);
            }
        }
    }
    return Value(flat, {static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)});
}

// the legs a and b share a line (valid_dipole_n of MadFKS)
bool shares_line(const nested_vector2<int>& colors, std::size_t a, std::size_t b) {
    for (int ca : colors.at(a)) {
        for (int cb : colors.at(b)) {
            if (ca != 0 && cb != 0 && std::abs(ca) == std::abs(cb)) {
                return true;
            }
        }
    }
    return false;
}

const std::string WHO = "MCatNLODelta";

} // namespace

MCatNLOSudakov::MCatNLOSudakov(
    const std::vector<double>& scales,
    const std::vector<double>& masses,
    const std::vector<double>& values
) :
    scales(scales), masses(masses), values(values) {
    if (scales.size() < 2 || masses.size() < 2) {
        throw std::invalid_argument(
            "MCatNLOSudakov: at least two knots of the scale and the mass expected"
        );
    }
    if (values.size() !=
        sudakov_types * sudakov_flavors * scales.size() * masses.size()) {
        throw std::invalid_argument(
            "MCatNLOSudakov: one table of the knots per type and flavor expected"
        );
    }
    for (const auto& knots : {scales, masses}) {
        for (std::size_t k = 1; k < knots.size(); ++k) {
            if (!(knots.at(k) > knots.at(k - 1))) {
                throw std::invalid_argument(
                    "MCatNLOSudakov: increasing knots expected"
                );
            }
        }
    }
}

void MCatNLOSudakov::initialize_globals(
    ContextPtr context, const std::string& prefix
) const {
    bool is_cpu = context->device() == cpu_device();
    for (auto [name, data] :
         {std::pair<std::string, const std::vector<double>*>{
              "mcatnlo_sudakov_scales", &scales
          },
          {"mcatnlo_sudakov_masses", &masses},
          {"mcatnlo_sudakov_values", &values}}) {
        auto global = context->define_global(
            prefixed_name(prefix, name), DataType::dt_float64, {data->size()}
        );
        Tensor tensor =
            is_cpu ? global : Tensor(DataType::dt_float64, {1, data->size()});
        auto view = tensor.view<double, 2>()[0];
        for (std::size_t k = 0; k < data->size(); ++k) {
            view[k] = data->at(k);
        }
        if (!is_cpu) {
            global.copy_from(tensor);
        }
    }
}

MCatNLODelta::MCatNLODelta(
    const std::vector<FKSConfiguration>& configurations,
    const nested_vector4<int>& event_colors,
    const nested_vector3<int>& born_color_flows,
    const std::vector<double>& born_masses,
    const std::vector<int>& born_pdgs,
    const nested_vector2<int>& beam_flavors,
    const MCatNLOSudakov& sudakov,
    const std::optional<PdfGrid>& pdf_grid,
    const std::optional<PdfGrid>& pdf_grid2,
    const std::array<bool, 2>& densities,
    double charm_mass,
    double bottom_mass,
    int max_jet_flavor,
    double shower_scale_factor,
    double collider_energy,
    const std::string& pdf_prefix,
    const std::string& pdf2_prefix,
    const std::string& sudakov_prefix
) :
    FunctionGenerator(
        WHO,
        [&] {
            int n = static_cast<int>(check_fks_configurations(configurations, WHO));
            return NamedVector<Type>{
                {"momenta", batch_four_vec_array(n)},
                {"born_momenta", batch_four_vec_array(n - 1)},
                {"born_x1", batch_float},
                {"born_x2", batch_float},
                {"fks_index", batch_int},
                {"color_flow", batch_int},
                {"side", batch_int},
                {"gate", batch_float},
                {"has_event", batch_float},
                {"scale_hard", batch_float},
                {"reference_scale", batch_float},
            };
        }(),
        [&] {
            int n = static_cast<int>(configurations.at(0).particle_count());
            return NamedVector<Type>{
                {"probne", batch_float},
                {"h_lines", Type(DataType::dt_float64, batch_size, {n, 2})},
                {"s_lines", Type(DataType::dt_float64, batch_size, {n - 1, 2})},
                {"status", batch_int},
            };
        }()
    ),
    _born_masses(born_masses),
    _q_min{0., 0.},
    _q_max{0., 0.},
    _scale_count(sudakov.scales.size()),
    _mass_count(sudakov.masses.size()),
    _sudakov_prefix(sudakov_prefix) {
    std::size_t n = configurations.at(0).particle_count();
    std::size_t flows = born_color_flows.size();
    if (n - 1 > max_particles) {
        throw std::invalid_argument(
            WHO + ": at most " + std::to_string(max_particles) + " Born particles"
        );
    }
    if (flows == 0 || born_masses.size() != n - 1 || born_pdgs.size() != n - 1) {
        throw std::invalid_argument(
            WHO + ": a Born flow and one mass and PDG code per Born leg expected"
        );
    }
    nested_vector3<int> flow_colors;
    for (const auto& flow : born_color_flows) {
        if (flow.size() != n - 1) {
            throw std::invalid_argument(
                WHO + ": the Born flows give the colors of each Born leg"
            );
        }
        for (const auto& leg : flow) {
            if (leg.size() != 2) {
                throw std::invalid_argument(
                    WHO + ": a color and an anticolor per Born leg expected"
                );
            }
        }
        flow_colors.push_back(flow);
    }
    _born_colors = nested_vector3<me_int_t>(
        flows, nested_vector2<me_int_t>(n - 1, std::vector<me_int_t>(2))
    );
    for (std::size_t f = 0; f < flows; ++f) {
        for (std::size_t k = 0; k < n - 1; ++k) {
            for (std::size_t s = 0; s < 2; ++s) {
                _born_colors.at(f).at(k).at(s) = born_color_flows.at(f).at(k).at(s);
            }
        }
    }
    for (int pdg : born_pdgs) {
        _born_pdgs.push_back(pdg);
    }
    if (event_colors.size() != configurations.size()) {
        throw std::invalid_argument(
            WHO + ": the colors of the H events of each configuration expected"
        );
    }
    for (std::size_t c = 0; c < configurations.size(); ++c) {
        const auto& config = configurations.at(c);
        if (config.incoming != 2) {
            throw std::invalid_argument(WHO + " needs two incoming particles");
        }
        if (config.qed_splitting()) {
            throw std::invalid_argument(WHO + " supports the QCD splittings");
        }
        if (config.i_fks <= config.j_fks) {
            throw std::invalid_argument(WHO + ": i after j expected");
        }
        _fks_i.push_back(static_cast<me_int_t>(config.i_fks));
        _fks_j.push_back(static_cast<me_int_t>(config.j_fks));
        _real_pdgs.emplace_back(config.pdgs.begin(), config.pdgs.end());
        const auto& colors = event_colors.at(c);
        if (colors.size() != flows) {
            throw std::invalid_argument(
                WHO + ": the colors of the H events of each Born flow expected"
            );
        }
        std::vector<std::vector<me_int_t>> rows;
        for (const auto& per_flow : colors) {
            if (per_flow.size() != 2) {
                throw std::invalid_argument(
                    WHO + ": the colors of the H events of both sides expected"
                );
            }
            for (const auto& legs : per_flow) {
                if (legs.size() != 2 * n) {
                    throw std::invalid_argument(
                        WHO +
                        ": a color and an anticolor per leg of the real process "
                        "expected"
                    );
                }
                rows.emplace_back(legs.begin(), legs.end());
            }
        }
        _event_colors.push_back(rows);
        // set_QCD_flows: a flow is special for a gluon mother whose color and
        // anticolor both go to one other gluon
        std::size_t mother = config.born_j_fks();
        std::vector<me_int_t> special;
        for (const auto& colors_f : flow_colors) {
            int c1 = colors_f.at(mother).at(0), c2 = colors_f.at(mother).at(1);
            bool found = false;
            for (std::size_t j = 0; j < n - 1 && c1 != 0 && c2 != 0; ++j) {
                if (j == mother) {
                    continue;
                }
                bool across = (j < 2) != (mother < 2);
                int to_c1 = colors_f.at(j).at(across ? 0 : 1);
                int to_c2 = colors_f.at(j).at(across ? 1 : 0);
                found = found || (to_c1 == c1 && to_c2 == c2);
            }
            special.push_back(found ? 1 : 0);
        }
        _special.push_back(special);
    }
    if (beam_flavors.size() != 2) {
        throw std::invalid_argument(WHO + ": the Born flavors of both beams expected");
    }
    for (std::size_t beam = 0; beam < 2; ++beam) {
        const auto& grid = beam == 1 && pdf_grid2 ? pdf_grid2 : pdf_grid;
        bool colored = false;
        for (const auto& flow : flow_colors) {
            colored = colored || flow.at(beam).at(0) != 0 || flow.at(beam).at(1) != 0;
        }
        if (!grid || !densities.at(beam)) {
            if (colored) {
                throw std::invalid_argument(
                    WHO + ": a colored incoming parton needs the densities of its beam"
                );
            }
            continue;
        }
        std::vector<int> pids;
        for (int pid : beam_flavors.at(beam)) {
            if (std::find(grid->pids.begin(), grid->pids.end(), pid) !=
                grid->pids.end()) {
                pids.push_back(pid);
            }
        }
        if (pids.empty()) {
            if (colored) {
                throw std::invalid_argument(
                    WHO + ": the grid has no density of the incoming partons"
                );
            }
            continue;
        }
        _pdfs.at(beam) = PartonDensity(
            *grid, pids, false, beam == 1 && pdf_grid2 ? pdf2_prefix : pdf_prefix
        );
        _q_min.at(beam) = grid->q.front();
        _q_max.at(beam) = grid->q.back();
    }
    _options = {
        charm_mass,
        bottom_mass,
        static_cast<double>(max_jet_flavor),
        shower_scale_factor,
        collider_energy
    };
}

NamedVector<Value> MCatNLODelta::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto [connections, counts, pdf_scales, h_lines, s_lines, status] =
        fb.mcatnlo_delta_scales(
            args.at("momenta"),
            args.at("born_momenta"),
            args.at("fks_index"),
            args.at("color_flow"),
            args.at("side"),
            args.at("gate"),
            args.at("has_event"),
            args.at("scale_hard"),
            args.at("reference_scale"),
            _fks_i,
            _fks_j,
            table2(_real_pdgs),
            table3(_event_colors),
            table3(_born_colors),
            table2(_special),
            _born_masses,
            _options
        );
    // the sums of the PDFs of the Born flavors of each incoming leg at the
    // scales of its connections, kept within the grid as the luminosity, one
    // for a beam without densities
    Value batch_size = fb.batch_size({args.at("born_x1")});
    ValueVec beams;
    for (std::size_t beam = 0; beam < 2; ++beam) {
        ValueVec sums;
        ValueVec scales = fb.unstack(fb.unstack(pdf_scales).at(beam));
        for (Value q : scales) {
            if (!_pdfs.at(beam)) {
                sums.push_back(fb.full({1., batch_size}));
                continue;
            }
            q = fb.min(
                fb.max(q, fb.full({_q_min.at(beam), batch_size})),
                fb.full({_q_max.at(beam), batch_size})
            );
            Value x = args.at(beam == 0 ? "born_x1" : "born_x2");
            sums.push_back(
                fb.reduce_sum(_pdfs.at(beam)->build_function(fb, {x, q}).at(0))
            );
        }
        beams.push_back(fb.stack(sums));
    }
    auto global = [&](const std::string& name, std::size_t size) {
        return fb.global(
            prefixed_name(_sudakov_prefix, name),
            DataType::dt_float64,
            {static_cast<int>(size)}
        );
    };
    Value probne = fb.mcatnlo_delta_probability(
        connections,
        counts,
        fb.stack(beams),
        _born_pdgs,
        global("mcatnlo_sudakov_scales", _scale_count),
        global("mcatnlo_sudakov_masses", _mass_count),
        global(
            "mcatnlo_sudakov_values",
            sudakov_types * sudakov_flavors * _scale_count * _mass_count
        )
    );
    return {
        {"probne", probne},
        {"h_lines", h_lines},
        {"s_lines", s_lines},
        {"status", status},
    };
}
