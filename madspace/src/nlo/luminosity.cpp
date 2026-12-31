#include "madspace/nlo/luminosity.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

using namespace madspace;

NLOLuminosity::NLOLuminosity(
    const nested_vector3<me_int_t>& flavors,
    const std::optional<PdfGrid>& pdf_grid,
    const std::optional<PdfGrid>& pdf_grid2,
    const std::string& pdf2_prefix,
    const std::array<bool, 2>& densities,
    bool sum_flavors,
    const nested_vector2<double>& factors,
    const std::optional<EELuminosity>& lepton_luminosity,
    const std::array<int, 2>& lepton_pdgs,
    const std::string& pdf_prefix,
    const std::array<bool, 2>& photon_beams,
    bool all_groups
) :
    FunctionGenerator(
        "NLOLuminosity",
        [&] {
            NamedVector<Type> args{{"x1", batch_float}, {"x2", batch_float}};
            if (lepton_luminosity) {
                args.push_back("one_minus_x1", batch_float);
                args.push_back("one_minus_x2", batch_float);
            }
            args.push_back("fact_scale1", batch_float);
            args.push_back("fact_scale2", batch_float);
            if (!sum_flavors) {
                args.push_back("flavor_index", batch_int);
            }
            if (!all_groups) {
                args.push_back("group_index", batch_int);
            }
            return args;
        }(),
        NamedVector<Type>{
            {"luminosity",
             all_groups ? batch_float_array(static_cast<int>(flavors.size()))
                        : batch_float}
        }
    ),
    _sum_flavors(sum_flavors),
    _all_groups(all_groups),
    _q_min{0., 0.},
    _q_max{0., 0.},
    _lepton_luminosity(lepton_luminosity),
    _photon_beams(photon_beams) {
    if (flavors.empty()) {
        throw std::invalid_argument("NLOLuminosity: no groups of flavors");
    }
    if (all_groups && !sum_flavors) {
        throw std::invalid_argument(
            "NLOLuminosity: the luminosity of all groups sums over their flavors"
        );
    }
    if (lepton_luminosity && pdf_grid) {
        throw std::invalid_argument(
            "NLOLuminosity: dressed leptons take no grid of hadrons"
        );
    }
    for (std::size_t beam = 0; beam < 2; ++beam) {
        if (photon_beams.at(beam) &&
            (lepton_luminosity || (pdf_grid && densities.at(beam)))) {
            throw std::invalid_argument(
                "NLOLuminosity: a beam of elastic photons takes no densities of a "
                "grid or of dressed leptons"
            );
        }
    }
    if (lepton_luminosity && !lepton_luminosity->beam_scales()) {
        throw std::invalid_argument(
            "NLOLuminosity: the luminosity of dressed leptons needs the scales "
            "of the beams"
        );
    }
    if (pdf_grid2 && !pdf_grid) {
        throw std::invalid_argument(
            "NLOLuminosity: a grid for the second beam needs one for the first"
        );
    }
    if (pdf_grid && !densities.at(0) && !densities.at(1)) {
        throw std::invalid_argument(
            "NLOLuminosity: a grid needs a beam with densities"
        );
    }
    if (!factors.empty() && factors.size() != flavors.size()) {
        throw std::invalid_argument(
            "NLOLuminosity: the factors need the groups of the flavors"
        );
    }
    std::size_t flavor_max = 0;
    for (std::size_t c = 0; c < flavors.size(); ++c) {
        const auto& group = flavors.at(c);
        if (group.empty()) {
            throw std::invalid_argument("NLOLuminosity: a group without flavors");
        }
        if (!factors.empty() && factors.at(c).size() != group.size()) {
            throw std::invalid_argument(
                "NLOLuminosity: a factor for each flavor of each group"
            );
        }
        for (const auto& flavor : group) {
            if (flavor.size() != 2) {
                throw std::invalid_argument(
                    "NLOLuminosity: a flavor needs the PDG codes of the two "
                    "incoming partons"
                );
            }
        }
        flavor_max = std::max(flavor_max, group.size());
    }
    // the flavors of each beam with densities in the grid, in their order
    std::array<std::vector<int>, 2> pids;
    for (std::size_t beam = 0; beam < 2; ++beam) {
        const auto& grid = beam == 1 && pdf_grid2 ? pdf_grid2 : pdf_grid;
        if (!grid || !densities.at(beam)) {
            continue;
        }
        std::set<int> beam_pids;
        for (const auto& group : flavors) {
            for (const auto& flavor : group) {
                int pid = static_cast<int>(flavor.at(beam));
                if (std::find(grid->pids.begin(), grid->pids.end(), pid) !=
                    grid->pids.end()) {
                    beam_pids.insert(pid);
                }
            }
        }
        pids.at(beam) = {beam_pids.begin(), beam_pids.end()};
        if (pids.at(beam).empty()) {
            // no density of the beam: PartonDensity still wants a flavor
            pids.at(beam).push_back(grid->pids.at(0));
        }
        _pdfs.at(beam) = PartonDensity(
            *grid,
            pids.at(beam),
            false,
            beam == 1 && pdf_grid2 ? pdf2_prefix : pdf_prefix
        );
        _q_min.at(beam) = grid->q.front();
        _q_max.at(beam) = grid->q.back();
    }
    // the positions of each flavor in the densities, -2 for none (no density),
    // 0 for a beam without densities (one), -1 after the last. The luminosity
    // of dressed leptons takes the place of the first beam, the second counts
    // one.
    for (std::size_t c = 0; c < flavors.size(); ++c) {
        std::vector<me_int_t> positions;
        for (const auto& flavor : flavors.at(c)) {
            if (lepton_luminosity) {
                bool leptons = flavor.at(0) == lepton_pdgs.at(0) &&
                    flavor.at(1) == lepton_pdgs.at(1);
                positions.push_back(leptons ? 0 : -2);
                positions.push_back(0);
                continue;
            }
            for (std::size_t beam = 0; beam < 2; ++beam) {
                if (photon_beams.at(beam)) {
                    // the photon, the only parton of the beam
                    positions.push_back(flavor.at(beam) == 22 ? 0 : -2);
                    continue;
                }
                if (!_pdfs.at(beam)) {
                    positions.push_back(0);
                    continue;
                }
                // the densities have the flavors of the grid only
                const auto& beam_pids = pids.at(beam);
                auto found = std::find(
                    beam_pids.begin(),
                    beam_pids.end(),
                    static_cast<int>(flavor.at(beam))
                );
                positions.push_back(
                    found == beam_pids.end()
                        ? -2
                        : static_cast<me_int_t>(found - beam_pids.begin())
                );
            }
        }
        positions.resize(2 * flavor_max, -1);
        _positions.push_back(positions);
        std::vector<double> weights = factors.empty()
            ? std::vector<double>(flavors.at(c).size(), 1.)
            : factors.at(c);
        weights.resize(flavor_max, 0.);
        _factors.push_back(weights);
    }
}

NLOLuminosity::Densities
NLOLuminosity::densities(FunctionBuilder& fb, const NamedVector<Value>& args) const {
    auto batch_size = fb.batch_size({args.at("x1")});
    std::array<Value, 2> pdfs, xs;
    for (std::size_t beam = 0; beam < 2; ++beam) {
        if (_lepton_luminosity && beam == 0) {
            // the luminosity of both beams, of the densities f, not x f
            auto luminosity = _lepton_luminosity->build_function(
                fb,
                {args.at("x1"),
                 args.at("one_minus_x1"),
                 args.at("x2"),
                 args.at("one_minus_x2"),
                 args.at("fact_scale1"),
                 args.at("fact_scale2"),
                 fb.full({0.5, batch_size})}
            );
            pdfs.at(beam) = fb.unsqueeze(luminosity.at(0));
            xs.at(beam) = fb.full({1., batch_size});
            continue;
        }
        if (_photon_beams.at(beam)) {
            Value x = args.at(beam == 0 ? "x1" : "x2");
            Value q = args.at(beam == 0 ? "fact_scale1" : "fact_scale2");
            pdfs.at(beam) =
                fb.unsqueeze(ElasticPhotonDensity().build_function(fb, {x, q}).at(0));
            xs.at(beam) = x;
            continue;
        }
        if (!_pdfs.at(beam)) {
            // a beam without densities: one per flavor
            auto one = fb.full({1., batch_size});
            pdfs.at(beam) = fb.unsqueeze(one);
            xs.at(beam) = one;
            continue;
        }
        Value x = args.at(beam == 0 ? "x1" : "x2");
        Value q = args.at(beam == 0 ? "fact_scale1" : "fact_scale2");
        q = fb.min(
            fb.max(q, fb.full({_q_min.at(beam), batch_size})),
            fb.full({_q_max.at(beam), batch_size})
        );
        pdfs.at(beam) = _pdfs.at(beam)->build_function(fb, {x, q}).at(0);
        xs.at(beam) = x;
    }
    return {pdfs, xs};
}

Value NLOLuminosity::group_luminosity(
    FunctionBuilder& fb, const Densities& densities, Value group, Value flavor
) const {
    return fb.nlo_luminosity(
        densities.pdfs.at(0),
        densities.pdfs.at(1),
        densities.xs.at(0),
        densities.xs.at(1),
        group,
        flavor,
        _positions,
        _factors
    );
}

NamedVector<Value> NLOLuminosity::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto batch_size = fb.batch_size({args.at("x1")});
    auto beams = densities(fb, args);
    Value flavor = _sum_flavors
        ? fb.full({static_cast<me_int_t>(-1), batch_size})
        : args.at("flavor_index");
    if (!_all_groups) {
        return {
            {"luminosity", group_luminosity(fb, beams, args.at("group_index"), flavor)}
        };
    }
    // every group from the same densities
    ValueVec groups;
    for (std::size_t c = 0; c < _positions.size(); ++c) {
        groups.push_back(group_luminosity(
            fb, beams, fb.full({static_cast<me_int_t>(c), batch_size}), flavor
        ));
    }
    return {{"luminosity", fb.stack(groups)}};
}
