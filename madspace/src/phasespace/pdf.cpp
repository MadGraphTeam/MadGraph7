#include "madspace/phasespace/pdf.hpp"

#include "madspace/phasespace/matrix_element.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>

using namespace madspace;

namespace {

std::string trim(const std::string_view& str) {
    return {
        std::find_if(str.begin(), str.end(), [](auto c) { return !std::isspace(c); }),
        std::find_if(str.rbegin(), str.rend(), [](auto c) {
            return !std::isspace(c);
        }).base()
    };
}

// from_chars instead of istream: same values, several times faster on big grids
template <typename T>
std::vector<T> read_numbers(std::string_view str) {
    std::vector<T> values;
    const char* pos = str.data();
    const char* end = pos + str.size();
    while (true) {
        while (pos != end && std::isspace(static_cast<unsigned char>(*pos))) {
            ++pos;
        }
        if (pos == end) {
            return values;
        }
        // istream accepted a leading '+', from_chars does not
        if (*pos == '+') {
            ++pos;
        }
        T value;
        auto [next, error] = std::from_chars(pos, end, value);
        if (error != std::errc{}) {
            throw std::invalid_argument(
                std::format("invalid number in grid line '{}'", str)
            );
        }
        values.push_back(value);
        pos = next;
    }
}

double grid_value(
    const PdfGrid& grid, std::size_t q_idx, std::size_t x_idx, std::size_t pid_idx
) {
    return grid.values.at(q_idx * grid.x.size() + x_idx).at(pid_idx);
}

double
ddx(const PdfGrid& grid, std::size_t q_idx, std::size_t x_idx, std::size_t pid_idx) {
    std::size_t x_idx_max = grid.logx.size() - 1;
    double del1 = x_idx == 0 ? 0. : grid.logx.at(x_idx) - grid.logx.at(x_idx - 1);
    double del2 =
        x_idx == x_idx_max ? 0. : grid.logx.at(x_idx + 1) - grid.logx.at(x_idx);
    if (x_idx == 0) {
        double val_mid = grid_value(grid, q_idx, x_idx, pid_idx);
        double val_high = grid_value(grid, q_idx, x_idx + 1, pid_idx);
        return (val_high - val_mid) / del2;
    } else if (x_idx == x_idx_max) {
        double val_low = grid_value(grid, q_idx, x_idx - 1, pid_idx);
        double val_mid = grid_value(grid, q_idx, x_idx, pid_idx);
        return (val_mid - val_low) / del1;
    } else {
        double val_low = grid_value(grid, q_idx, x_idx - 1, pid_idx);
        double val_mid = grid_value(grid, q_idx, x_idx, pid_idx);
        double val_high = grid_value(grid, q_idx, x_idx + 1, pid_idx);
        return 0.5 * ((val_high - val_mid) / del2 + (val_mid - val_low) / del1);
    }
}

std::array<double, 4> compute_logx_coeffs(
    const PdfGrid& grid, std::size_t q_idx, std::size_t x_idx, std::size_t pid_idx
) {
    double dlogx = grid.logx.at(x_idx + 1) - grid.logx.at(x_idx);
    double vl = grid_value(grid, q_idx, x_idx, pid_idx);
    double vh = grid_value(grid, q_idx, x_idx + 1, pid_idx);
    double vdl = ddx(grid, q_idx, x_idx, pid_idx) * dlogx;
    double vdh = ddx(grid, q_idx, x_idx + 1, pid_idx) * dlogx;
    return {vdh + vdl - 2 * vh + 2 * vl, 3 * vh - 3 * vl - 2 * vdl - vdh, vdl, vl};
}

std::array<double, 16> compute_coeffs(
    const PdfGrid& grid,
    std::size_t q_idx,
    std::size_t x_idx,
    std::size_t pid_idx,
    bool low_q,
    bool high_q
) {
    auto vl = compute_logx_coeffs(grid, q_idx, x_idx, pid_idx);
    auto vh = compute_logx_coeffs(grid, q_idx + 1, x_idx, pid_idx);
    double dlogq_0 =
        low_q ? 0. : 1. / (grid.logq2.at(q_idx) - grid.logq2.at(q_idx - 1));
    double dlogq_1 = grid.logq2.at(q_idx + 1) - grid.logq2.at(q_idx);
    double dlogq_2 =
        high_q ? 0. : 1. / (grid.logq2.at(q_idx + 2) - grid.logq2.at(q_idx + 1));
    std::array<double, 4> vdl, vdh;
    if (low_q) {
        auto vhh = compute_logx_coeffs(grid, q_idx + 2, x_idx, pid_idx);
        for (std::size_t i = 0; i < 4; ++i) {
            vdl[i] = vh[i] - vl[i];
            vdh[i] = 0.5 * (vdl[i] + (vhh[i] - vh[i]) * dlogq_1 * dlogq_2);
        }
    } else if (high_q) {
        auto vll = compute_logx_coeffs(grid, q_idx - 1, x_idx, pid_idx);
        for (std::size_t i = 0; i < 4; ++i) {
            vdh[i] = vh[i] - vl[i];
            vdl[i] = 0.5 * (vdh[i] + (vl[i] - vll[i]) * dlogq_1 * dlogq_0);
        }
    } else {
        auto vll = compute_logx_coeffs(grid, q_idx - 1, x_idx, pid_idx);
        auto vhh = compute_logx_coeffs(grid, q_idx + 2, x_idx, pid_idx);
        for (std::size_t i = 0; i < 4; ++i) {
            vdl[i] = 0.5 * (vh[i] - vl[i] + (vl[i] - vll[i]) * dlogq_1 * dlogq_0);
            vdh[i] = 0.5 * (vh[i] - vl[i] + (vhh[i] - vh[i]) * dlogq_1 * dlogq_2);
        }
    }
    return {
        vl[0],
        vl[1],
        vl[2],
        vl[3],
        vh[0],
        vh[1],
        vh[2],
        vh[3],
        vdl[0],
        vdl[1],
        vdl[2],
        vdl[3],
        vdh[0],
        vdh[1],
        vdh[2],
        vdh[3]
    };
}

void init_logq2(
    Tensor tensor,
    const std::vector<std::size_t>& region_sizes,
    const std::vector<double> logq2
) {
    // TODO: check shapes and device
    auto tensor_view = tensor.view<double, 2>()[0];
    std::size_t index_out = 1, index_in = 0;
    tensor_view[0] = -std::numeric_limits<double>::max();
    for (std::size_t region_size : region_sizes) {
        for (std::size_t i = index_in == 0 ? 0 : 1; i < region_size + 1;
             ++i, ++index_in, ++index_out) {
            tensor_view[index_out] = logq2.at(index_in);
        }
        ++index_in;
    }
    tensor_view[index_out] = std::numeric_limits<double>::max();
}

} // namespace

PdfGrid::PdfGrid(const std::string& file) {
    std::ifstream grid_file(file);
    if (!grid_file) {
        throw std::runtime_error(std::format("could not open file '{}'", file));
    }
    int line_type = 0;
    std::size_t expected_value_count = 0, x_index = 0, q_index = 0, q_start = 0;
    for (std::string line; std::getline(grid_file, line);) {
        // skip comments and remove leading and trailing spaces
        line = trim(line);
        if (line.find("#") == 0 || line == "") {
            continue;
        }

        switch (line_type) {
        case 0:
            if (line == "---") {
                line_type = 1;
            }
            break;
        case 1: {
            std::vector<double> new_x = read_numbers<double>(line);
            if (logx.size() == 0) {
                x = new_x;
            } else if (x != new_x) {
                throw std::invalid_argument(
                    "x values for different q regions must be equal"
                );
            }
            line_type = 2;
            break;
        }
        case 2: {
            std::vector<double> new_q = read_numbers<double>(line);
            if (q.size() != 0 && q.back() != new_q.at(0)) {
                throw std::invalid_argument("q regions must connect seamlessly");
            }
            q_start = q.size();
            q.insert(q.end(), new_q.begin(), new_q.end());
            region_sizes.push_back(new_q.size() - 1);
            line_type = 3;
            break;
        }
        case 3: {
            std::vector<int> new_pids = read_numbers<int>(line);
            if (pids.size() == 0) {
                pids = new_pids;
            } else if (pids != new_pids) {
                throw std::invalid_argument(
                    "particle ids for different q regions must be equal"
                );
            }
            expected_value_count = x.size() * (region_sizes.back() + 1);
            values.resize(values.size() + expected_value_count);
            x_index = 0;
            q_index = q_start;
            line_type = 4;
            break;
        }
        case 4:
            if (expected_value_count == 0) {
                if (line == "---") {
                    line_type = 1;
                } else {
                    throw std::invalid_argument("expected end of file or next section");
                }
            } else {
                std::vector<double> new_values = read_numbers<double>(line);
                if (new_values.size() != pids.size()) {
                    throw std::invalid_argument(
                        "exactly one grid value must be given for every PID"
                    );
                }
                values.at(q_index * x.size() + x_index) = new_values;
                ++q_index;
                if (q_index == q.size()) {
                    q_index = q_start;
                    ++x_index;
                }
                --expected_value_count;
            }
            break;
        }
    }
    if (expected_value_count != 0) {
        throw std::invalid_argument("expected more grid values");
    }
    logx.resize(x.size());
    std::transform(x.begin(), x.end(), logx.begin(), [](auto xi) {
        return std::log(xi);
    });
    logq2.resize(q.size());
    std::transform(q.begin(), q.end(), logq2.begin(), [](auto qi) {
        return 2. * std::log(qi);
    });
}

std::size_t PdfGrid::grid_point_count() const {
    // account for padding in x and q, and duplicates in q at region boundaries
    return (q_count() + 1) * (x.size() + 1);
}

std::size_t PdfGrid::q_count() const { return q.size() - region_sizes.size() + 1; }

void PdfGrid::initialize_coefficients(Tensor tensor) const {
    // TODO: check shapes and device
    tensor.zero();
    auto tensor_view = tensor.view<double, 4>()[0];
    std::size_t node_idx = x.size() + 2, q_idx = 0;
    for (std::size_t region_size : region_sizes) {
        for (std::size_t region_idx = 0; region_idx < region_size;
             ++region_idx, ++q_idx) {
            for (std::size_t x_idx = 0; x_idx < x.size() - 1; ++x_idx, ++node_idx) {
                for (std::size_t pid_idx = 0; pid_idx < pids.size(); ++pid_idx) {
                    auto coeffs = compute_coeffs(
                        *this,
                        q_idx,
                        x_idx,
                        pid_idx,
                        region_idx == 0,
                        region_idx == region_size - 1
                    );
                    for (std::size_t coeff_idx = 0; coeff_idx < coeffs.size();
                         ++coeff_idx) {
                        tensor_view[coeff_idx][pid_idx][node_idx] =
                            coeffs.at(coeff_idx);
                    }
                }
            }
            node_idx += 2;
        }
        ++q_idx;
    }
}

void PdfGrid::initialize_logx(Tensor tensor) const {
    // TODO: check shapes and device
    auto tensor_view = tensor.view<double, 2>()[0];
    std::size_t index_out = 1;
    tensor_view[0] = -std::numeric_limits<double>::max();
    for (double val : logx) {
        tensor_view[index_out] = val;
        ++index_out;
    }
    tensor_view[index_out] = std::numeric_limits<double>::max();
}

void PdfGrid::initialize_logq2(Tensor tensor) const {
    init_logq2(tensor, region_sizes, logq2);
}

std::vector<std::size_t> PdfGrid::coefficients_shape(bool batch_dim) const {
    if (batch_dim) {
        return {1, 16, pids.size(), grid_point_count()};
    } else {
        return {16, pids.size(), grid_point_count()};
    }
}

std::vector<std::size_t> PdfGrid::logx_shape(bool batch_dim) const {
    if (batch_dim) {
        return {1, x.size() + 2};
    } else {
        return {x.size() + 2};
    }
}

std::vector<std::size_t> PdfGrid::logq2_shape(bool batch_dim) const {
    if (batch_dim) {
        return {1, q_count() + 2};
    } else {
        return {q_count() + 2};
    }
}

namespace {

std::array<Tensor, 3>
define_pdf_globals(const PdfGrid& grid, ContextPtr context, const std::string& prefix) {
    return {
        context->define_global(
            prefixed_name(prefix, "pdf_logx"), DataType::dt_float64, grid.logx_shape()
        ),
        context->define_global(
            prefixed_name(prefix, "pdf_logq2"), DataType::dt_float64, grid.logq2_shape()
        ),
        context->define_global(
            prefixed_name(prefix, "pdf_coefficients"),
            DataType::dt_float64,
            grid.coefficients_shape()
        ),
    };
}

} // namespace

void PdfGrid::initialize_globals(ContextPtr context, const std::string& prefix) const {
    if (context->device() != cpu_device()) {
        upload_globals(context, prefix, host_tensors());
        return;
    }
    auto [logx_tensor, q2_tensor, coeffs_tensor] =
        define_pdf_globals(*this, context, prefix);
    initialize_logx(logx_tensor);
    initialize_logq2(q2_tensor);
    initialize_coefficients(coeffs_tensor);
}

std::array<Tensor, 3> PdfGrid::host_tensors() const {
    std::array<Tensor, 3> host{
        Tensor(DataType::dt_float64, logx_shape(true)),
        Tensor(DataType::dt_float64, logq2_shape(true)),
        Tensor(DataType::dt_float64, coefficients_shape(true)),
    };
    initialize_logx(host[0]);
    initialize_logq2(host[1]);
    initialize_coefficients(host[2]);
    return host;
}

void PdfGrid::upload_globals(
    ContextPtr context, const std::string& prefix, const std::array<Tensor, 3>& host
) const {
    // a CPU context keeps the host tensors: no zeroing and copying of fresh pages
    if (context->device() == cpu_device()) {
        context->adopt_global(prefixed_name(prefix, "pdf_logx"), host[0]);
        context->adopt_global(prefixed_name(prefix, "pdf_logq2"), host[1]);
        context->adopt_global(prefixed_name(prefix, "pdf_coefficients"), host[2]);
        return;
    }
    auto globals = define_pdf_globals(*this, context, prefix);
    for (std::size_t i = 0; i < globals.size(); ++i) {
        globals[i].copy_from(host[i]);
    }
}

PartonDensity::PartonDensity(
    const PdfGrid& grid,
    const std::vector<int>& pids,
    bool dynamic_pid,
    const std::string& prefix
) :
    FunctionGenerator(
        "PartonDensity",
        [&] {
            NamedVector<Type> arg_types{{"x", batch_float}, {"q", batch_float}};
            if (dynamic_pid) {
                arg_types.push_back("flavor_index", batch_int);
            }
            return arg_types;
        }(),
        {{"pdf", dynamic_pid ? batch_float : batch_float_array(pids.size())}}
    ),
    _prefix(prefix),
    _dynamic_pid(dynamic_pid),
    _logx_shape(grid.logx_shape()),
    _logq2_shape(grid.logq2_shape()),
    _coeffs_shape(grid.coefficients_shape()) {
    for (int pid : pids) {
        auto find_pid = std::find(grid.pids.begin(), grid.pids.end(), pid);
        if (find_pid == grid.pids.end()) {
            throw std::invalid_argument(
                std::format("PID {} not found in pdf grid", pid)
            );
        }
        _pid_indices.push_back(find_pid - grid.pids.begin());
    }
}

PartonDensity::PartonDensity(
    const CustomPdf& custom_pdf,
    const std::vector<int>& pids,
    int beam_index,
    bool dynamic_pid
) :
    FunctionGenerator(
        "PartonDensity",
        [&] {
            NamedVector<Type> arg_types{{"x", batch_float}, {"q", batch_float}};
            if (dynamic_pid) {
                arg_types.push_back("flavor_index", batch_int);
            }
            return arg_types;
        }(),
        {{"pdf", dynamic_pid ? batch_float : batch_float_array(pids.size())}}
    ),
    _pids(pids.begin(), pids.end()),
    _custom_pdf(custom_pdf),
    _beam_index(beam_index),
    _dynamic_pid(dynamic_pid) {}

PartonDensity::PartonDensity(
    const EvaFlux& eva,
    const std::vector<int>& pids,
    int beam_index,
    bool dynamic_pid
) :
    FunctionGenerator(
        "PartonDensity",
        [&] {
            NamedVector<Type> arg_types{{"x", batch_float}, {"q", batch_float}};
            if (dynamic_pid) {
                arg_types.push_back("flavor_index", batch_int);
            }
            return arg_types;
        }(),
        {{"pdf", dynamic_pid ? batch_float : batch_float_array(pids.size())}}
    ),
    _pids(pids.begin(), pids.end()),
    _eva(true),
    _beam_index(beam_index),
    _dynamic_pid(dynamic_pid) {
    if (beam_index != 0 && beam_index != 1) {
        throw std::invalid_argument("EVA: the beam index must be 0 or 1");
    }
    for (int pid : pids) {
        _eva_params.push_back(eva.parameters(pid, beam_index));
    }
    if (_eva_params.empty()) {
        _eva_params.push_back(std::vector<double>(EvaFlux::parameter_count, 0.));
    }
}

NamedVector<Value> PartonDensity::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto x = args.at(0);
    auto q = args.at(1);
    if (_eva) {
        auto batch_size = fb.batch_size({x});
        auto helicity = fb.full({static_cast<me_int_t>(EvaFlux::helicity_sum), batch_size});
        if (_dynamic_pid) {
            return {{"pdf", fb.eva_density(x, q, helicity, args.at(2), _eva_params)}};
        }
        ValueVec pdfs;
        for (std::size_t i = 0; i < _pids.size(); ++i) {
            auto config = fb.full({static_cast<me_int_t>(i), batch_size});
            pdfs.push_back(fb.eva_density(x, q, helicity, config, _eva_params));
        }
        return {{"pdf", fb.stack(pdfs)}};
    }
    if (_custom_pdf) {
        MatrixElement function(
            _custom_pdf->function_index,
            0,
            {MatrixElement::momentum_fraction_in,
             MatrixElement::scale_in,
             MatrixElement::pdg_id_in,
             MatrixElement::beam_index_in},
            {MatrixElement::pdf_out}
        );
        auto batch_size = fb.batch_size({x});
        auto beam_index = fb.full({_beam_index, batch_size});
        if (_dynamic_pid) {
            auto pid = fb.gather_int(args.at(2), _pids);
            return {
                {"pdf", function.build_function(fb, {x, q, pid, beam_index}).at(0)}
            };
        }
        ValueVec pdfs;
        for (me_int_t pid : _pids) {
            auto pid_value = fb.full({pid, batch_size});
            pdfs.push_back(
                function.build_function(fb, {x, q, pid_value, beam_index}).at(0)
            );
        }
        return {{"pdf", fb.stack(pdfs)}};
    }
    auto grid_logx = fb.global(
        prefixed_name(_prefix, "pdf_logx"),
        DataType::dt_float64,
        {_logx_shape.begin(), _logx_shape.end()}
    );
    auto grid_logq2 = fb.global(
        prefixed_name(_prefix, "pdf_logq2"),
        DataType::dt_float64,
        {_logq2_shape.begin(), _logq2_shape.end()}
    );
    auto grid_coeffs = fb.global(
        prefixed_name(_prefix, "pdf_coefficients"),
        DataType::dt_float64,
        {_coeffs_shape.begin(), _coeffs_shape.end()}
    );
    if (_dynamic_pid) {
        // TODO: stack/unstack always copy. add instructions to avoid that
        auto indices = fb.unsqueeze(fb.gather_int(args.at(2), _pid_indices));
        auto pdf =
            fb.interpolate_pdf(x, q, indices, grid_logx, grid_logq2, grid_coeffs);
        return {{"pdf", fb.squeeze(pdf)}};
    } else {
        return {
            {"pdf",
             fb.interpolate_pdf(x, q, _pid_indices, grid_logx, grid_logq2, grid_coeffs)}
        };
    }
}

EEPartonDensity::EEPartonDensity(
    const PdfGrid& grid,
    const std::vector<int>& pids,
    const std::vector<double>& exponent_offsets,
    double alpha_em,
    double lepton_mass,
    const std::string& prefix
) :
    FunctionGenerator(
        "EEPartonDensity",
        {{"x", batch_float},
         {"omx", batch_float},
         {"q", batch_float},
         {"component_index", batch_int}},
        {{"pdf", batch_float}}
    ),
    _density(grid, pids, true, prefix),
    _offsets(exponent_offsets),
    _alpha_em(alpha_em),
    _lepton_mass(lepton_mass),
    _prefix(prefix) {
    if (exponent_offsets.size() != pids.size()) {
        throw std::invalid_argument(std::format(
            "EEPartonDensity: {} exponent offsets for {} pids",
            exponent_offsets.size(),
            pids.size()
        ));
    }
    if (lepton_mass <= 0.) {
        throw std::invalid_argument("EEPartonDensity: lepton mass must be positive");
    }
}

// beta(Q) = (alpha/pi) (log(Q^2/m^2) - 1) is affine in log(Q), so the exponent
// of (1-x) splits into a per-event part and a per-component constant:
//
//   -kappa + p = beta + (p - kappa0) = 2A log Q + (offset - 2A log m - A)
//
// with A = alpha/pi. Everything that does not depend on the event is folded
// into the constant here, host side.
namespace {
double exponent_constant(double offset, double alpha_em, double lepton_mass) {
    double a = alpha_em / M_PI;
    return offset - 2. * a * std::log(lepton_mass) - a;
}
} // namespace

void EEPartonDensity::initialize_globals(ContextPtr context) const {
    std::vector<std::size_t> shape{_offsets.size()};
    auto global = context->define_global(
        prefixed_name(_prefix, "eepdf_exponent"), DataType::dt_float64, shape
    );
    bool is_cpu = context->device() == cpu_device();
    Tensor tensor = is_cpu ? global : Tensor(DataType::dt_float64, {1, _offsets.size()});
    auto view = tensor.view<double, 2>()[0];
    for (std::size_t i = 0; i < _offsets.size(); ++i) {
        view[i] = exponent_constant(_offsets[i], _alpha_em, _lepton_mass);
    }
    if (!is_cpu) {
        global.copy_from(tensor);
    }
}

NamedVector<Value> EEPartonDensity::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto x = args.at(0);
    auto omx = args.at(1);
    auto q = args.at(2);
    auto index = args.at(3);

    auto reduced = _density.build_function(fb, ValueVec{x, q, index}).at(0);

    auto exponents = fb.global(
        prefixed_name(_prefix, "eepdf_exponent"),
        DataType::dt_float64,
        {static_cast<int>(_offsets.size())}
    );
    auto constant = fb.gather(index, exponents);
    auto two_a = fb.full(
        {2. * _alpha_em / M_PI, fb.batch_size({q})}
    );
    auto exponent = fb.add(fb.mul(two_a, fb.log(q)), constant);
    return {{"pdf", fb.mul(reduced, fb.pow(omx, exponent))}};
}

EELuminosity::EELuminosity(
    const PdfGrid& grid,
    const std::vector<int>& pids1,
    const std::vector<int>& pids2,
    const std::vector<double>& offsets1,
    const std::vector<double>& offsets2,
    double alpha_em,
    double lepton_mass,
    const std::string& prefix
) :
    FunctionGenerator(
        "EELuminosity",
        {{"x1", batch_float},
         {"omx1", batch_float},
         {"x2", batch_float},
         {"omx2", batch_float},
         {"q", batch_float},
         {"r", batch_float}},
        {{"luminosity", batch_float}, {"component_index", batch_int}}
    ),
    _density1(grid, pids1, false, prefix),
    _density2(grid, pids2, false, prefix),
    _offsets1(offsets1),
    _offsets2(offsets2),
    _alpha_em(alpha_em),
    _lepton_mass(lepton_mass) {
    if (pids1.size() != pids2.size()) {
        throw std::invalid_argument(std::format(
            "EELuminosity: {} components on beam 1 but {} on beam 2; the two "
            "are paired term by term and must correspond",
            pids1.size(),
            pids2.size()
        ));
    }
    if (offsets1.size() != pids1.size() || offsets2.size() != pids2.size()) {
        throw std::invalid_argument(
            "EELuminosity: one exponent offset is needed per component and beam"
        );
    }
    if (pids1.empty()) {
        throw std::invalid_argument("EELuminosity: no components given");
    }
    if (lepton_mass <= 0.) {
        throw std::invalid_argument("EELuminosity: lepton mass must be positive");
    }
}

NamedVector<Value> EELuminosity::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto x1 = args.at(0), omx1 = args.at(1);
    auto x2 = args.at(2), omx2 = args.at(3);
    auto q = args.at(4), r = args.at(5);
    auto batch = fb.batch_size({q});

    // one interpolation per beam for all components, then pick them apart;
    // calling the interpolation once per component would redo its search
    auto reduced1 = _density1.build_function(fb, ValueVec{x1, q}).at(0);
    auto reduced2 = _density2.build_function(fb, ValueVec{x2, q}).at(0);

    auto log_q = fb.log(q);
    auto two_a = fb.full({2. * _alpha_em / M_PI, batch});
    auto beta_part = fb.mul(two_a, log_q);

    std::size_t n_comp = _offsets1.size();
    ValueVec products, weights;
    for (std::size_t n = 0; n < n_comp; ++n) {
        auto index = fb.full({static_cast<me_int_t>(n), batch});
        auto exp1 = fb.add(
            beta_part,
            fb.full({exponent_constant(_offsets1[n], _alpha_em, _lepton_mass), batch})
        );
        auto exp2 = fb.add(
            beta_part,
            fb.full({exponent_constant(_offsets2[n], _alpha_em, _lepton_mass), batch})
        );
        auto f1 = fb.mul(fb.gather(index, reduced1), fb.pow(omx1, exp1));
        auto f2 = fb.mul(fb.gather(index, reduced2), fb.pow(omx2, exp2));
        auto product = fb.mul(f1, f2);
        products.push_back(product);
        weights.push_back(fb.abs(product));
    }

    auto luminosity = fb.sum(products);
    // components may be individually negative, so sample on |f1 f2| -- the
    // convention PD(0) uses when it accumulates DABS(PD(IPROC)) in auto_dsig.f
    auto total = fb.max(fb.sum(weights), fb.full({1e-300, batch}));
    ValueVec probs;
    for (auto& w : weights) {
        probs.push_back(fb.div(w, total));
    }
    auto sampled = fb.sample_discrete_probs(r, fb.stack(probs));
    return {{"luminosity", luminosity}, {"component_index", sampled[0]}};
}

namespace {
std::vector<int> single_table_pid(const PdfGrid& grid) {
    if (grid.pids.size() != 1) {
        throw std::invalid_argument(std::format(
            "TabulatedLuminosity: the table must hold exactly one flavour, not {}",
            grid.pids.size()
        ));
    }
    return grid.pids;
}
} // namespace

TabulatedLuminosity::TabulatedLuminosity(
    const PdfGrid& grid, const std::string& prefix
) :
    FunctionGenerator(
        "TabulatedLuminosity",
        {{"x1", batch_float}, {"x2", batch_float}},
        {{"luminosity", batch_float}}
    ),
    _density(grid, single_table_pid(grid), true, prefix) {}

NamedVector<Value> TabulatedLuminosity::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto x1 = args.at(0), x2 = args.at(1);
    auto flavor = fb.full({static_cast<me_int_t>(0), fb.batch_size({x1})});
    // the table's q axis is x2
    auto lum = _density.build_function(fb, ValueVec{x1, x2, flavor}).at(0);
    // a luminosity is never negative, but the bicubic interpolation can
    // undershoot between knots where it falls steeply (the form-factor dips
    // of an ion's photon flux at large x): never a negative weight
    return {{"luminosity", fb.max(lum, Value(0.))}};
}

AlphaSGrid::AlphaSGrid(const std::string& file) {
    std::ifstream grid_file(file);
    if (!grid_file) {
        throw std::runtime_error(std::format("could not open file '{}'", file));
    }
    for (std::string line; std::getline(grid_file, line);) {
        line = trim(line);

        // minimalistic parser to read yaml-like data
        // does the job in practice, but makes a lot of assumptions on the
        // structure of the data
        auto colon_pos = std::find(line.begin(), line.end(), ':');
        if (colon_pos == line.end()) {
            continue;
        }
        auto key = trim({line.begin(), colon_pos});
        auto value = trim({colon_pos + 1, line.end()});
        bool is_q;
        if (key == "AlphaS_Qs") {
            is_q = true;
        } else if (key == "AlphaS_Vals") {
            is_q = false;
        } else {
            continue;
        }
        auto list_begin = std::find(value.begin(), value.end(), '[');
        if (list_begin == value.end()) {
            throw std::runtime_error("expected list of values");
        }
        line = {list_begin + 1, value.end()};
        std::stringstream all_values;
        do {
            auto list_end = std::find(line.begin(), line.end(), ']');
            if (list_end == line.end()) {
                all_values << line;
            } else {
                all_values << std::string_view{line.begin(), list_end};
                break;
            }
        } while (std::getline(grid_file, line));
        std::vector<double> val_list;
        for (auto val_range : std::views::split(all_values.str(), ',')) {
            auto val_str = trim({val_range.begin(), val_range.end()});
            if (val_str.empty()) {
                continue;
            }
            val_list.push_back(std::stod(val_str));
        }
        if (is_q) {
            q = val_list;
            region_sizes.push_back(0);
            for (auto [q1, q2] : zip(q, q | std::views::drop(1))) {
                if (q1 == q2) {
                    region_sizes.push_back(0);
                } else {
                    ++region_sizes.back();
                }
            }
            logq2.resize(q.size());
            std::transform(q.begin(), q.end(), logq2.begin(), [](auto qi) {
                return 2. * std::log(qi);
            });
        } else {
            values = val_list;
        }
    }
}

std::size_t AlphaSGrid::q_count() const { return q.size() - region_sizes.size() + 1; }

void AlphaSGrid::initialize_coefficients(Tensor tensor) const {
    // TODO: check shapes and device
    tensor.zero();
    auto tensor_view = tensor.view<double, 3>()[0];
    std::size_t grid_idx = 1, q_idx = 0;
    for (std::size_t region_size : region_sizes) {
        for (std::size_t region_idx = 0; region_idx < region_size;
             ++region_idx, ++q_idx, ++grid_idx) {
            auto diff = [&](std::size_t i) {
                return (values.at(i + 1) - values.at(i)) /
                    (logq2.at(i + 1) - logq2.at(i));
            };
            double diff0, diff1;
            if (region_idx == 0) {
                diff0 = diff(q_idx);
                diff1 = 0.5 * (diff(q_idx + 1) + diff(q_idx));
            } else if (region_idx == region_size - 1) {
                diff0 = 0.5 * (diff(q_idx) + diff(q_idx - 1));
                diff1 = diff(q_idx);
            } else {
                diff0 = 0.5 * (diff(q_idx) + diff(q_idx - 1));
                diff1 = 0.5 * (diff(q_idx + 1) + diff(q_idx));
            }
            double dlogq2 = logq2.at(q_idx + 1) - logq2.at(q_idx);
            tensor_view[0][grid_idx] = values.at(q_idx);
            tensor_view[1][grid_idx] = values.at(q_idx + 1);
            tensor_view[2][grid_idx] = diff0 * dlogq2;
            tensor_view[3][grid_idx] = diff1 * dlogq2;
        }
        ++q_idx;
    }
    // the extrapolation of AlphaS_Ipol of LHAPDF in the padding segments: below
    // the grid alpha_s at the first knot and the logarithmic gradient to the
    // next knot of another q (a first knot can be a flavor threshold), which
    // kernel_interpolate_alpha_s takes as a power of q^2, and above the grid
    // the last value at both ends of the cubic
    std::size_t next = 1;
    while (q.at(next) == q.at(0)) {
        ++next;
    }
    tensor_view[0][0] = values.at(0);
    tensor_view[1][0] =
        std::log(values.at(next) / values.at(0)) / (logq2.at(next) - logq2.at(0));
    tensor_view[0][grid_idx] = values.back();
    tensor_view[1][grid_idx] = values.back();
}

void AlphaSGrid::initialize_logq2(Tensor tensor) const {
    init_logq2(tensor, region_sizes, logq2);
}

std::vector<std::size_t> AlphaSGrid::coefficients_shape(bool batch_dim) const {
    if (batch_dim) {
        return {1, 4, q_count() + 1};
    } else {
        return {4, q_count() + 1};
    }
}

std::vector<std::size_t> AlphaSGrid::logq2_shape(bool batch_dim) const {
    if (batch_dim) {
        return {1, q_count() + 2};
    } else {
        return {q_count() + 2};
    }
}

void AlphaSGrid::initialize_globals(
    ContextPtr context, const std::string& prefix
) const {
    auto q2_tensor_global = context->define_global(
        prefixed_name(prefix, "alpha_s_logq2"), DataType::dt_float64, logq2_shape()
    );
    auto coeffs_tensor_global = context->define_global(
        prefixed_name(prefix, "alpha_s_coefficients"),
        DataType::dt_float64,
        coefficients_shape()
    );
    bool is_cpu = context->device() == cpu_device();
    Tensor logx_tensor, q2_tensor, coeffs_tensor;
    if (is_cpu) {
        q2_tensor = q2_tensor_global;
        coeffs_tensor = coeffs_tensor_global;
    } else {
        q2_tensor = Tensor(DataType::dt_float64, logq2_shape(true));
        coeffs_tensor = Tensor(DataType::dt_float64, coefficients_shape(true));
    }
    initialize_logq2(q2_tensor);
    initialize_coefficients(coeffs_tensor);
    if (!is_cpu) {
        q2_tensor_global.copy_from(q2_tensor);
        coeffs_tensor_global.copy_from(coeffs_tensor);
    }
}

RunningCoupling::RunningCoupling(const AlphaSGrid& grid, const std::string& prefix) :
    FunctionGenerator(
        "RunningCoupling", {{"q", batch_float}}, {{"alpha_s", batch_float}}
    ),
    _prefix(prefix),
    _logq2_shape(grid.logq2_shape()),
    _coeffs_shape(grid.coefficients_shape()) {}

NamedVector<Value> RunningCoupling::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto q = args.at(0);
    auto grid_logq2 = fb.global(
        prefixed_name(_prefix, "alpha_s_logq2"),
        DataType::dt_float64,
        {_logq2_shape.begin(), _logq2_shape.end()}
    );
    auto grid_coeffs = fb.global(
        prefixed_name(_prefix, "alpha_s_coefficients"),
        DataType::dt_float64,
        {_coeffs_shape.begin(), _coeffs_shape.end()}
    );
    return {{"alpha_s", fb.interpolate_alpha_s(q, grid_logq2, grid_coeffs)}};
}
