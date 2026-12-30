#include "madspace/nlo/iteration_state.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

#include "madspace/util.hpp"

using namespace madspace;

namespace {

// the outputs of an integrand summed for the results, in this order
const std::vector<std::string> value_names{
    "weight",
    "lo_weight",
    "virtual_residual",
    "scale_variations",
    "pdf_variations",
    "ew_sudakov_weights",
    "signed_weight",
};

// the ridge of the fit of the virtual over the effective number of points, in
// features of unit mean square: about the ratio of the squared residuals with the
// fit and with the ratio alone. For p p > t t~ j it halves the squared residual of
// 30 points, and that of 200 is the same without it
constexpr double ridge = 0.3;

// whether all or none of the names are outputs
template <typename IndexMap>
bool all_or_none(const IndexMap& index_map, const std::vector<std::string>& names) {
    std::size_t present = 0;
    for (auto& name : names) {
        present += index_map.contains(name);
    }
    if (present != 0 && present != names.size()) {
        throw std::invalid_argument(
            "NLOIterationState: the outputs of a part of the state are not all there"
        );
    }
    return present != 0;
}

} // namespace

NLOIterationState::NLOIterationState(
    const NamedVector<Type>& event_types,
    const std::string& probability_name,
    const std::string& fraction_name,
    const std::string& coefficients_name,
    std::size_t configuration_count,
    double virtual_fraction,
    double min_virtual_fraction,
    double floor,
    bool adapt_probabilities
) :
    _event_types(event_types),
    _probability_name(probability_name),
    _fraction_name(fraction_name),
    _coefficients_name(coefficients_name),
    _fraction(virtual_fraction),
    _min_fraction(min_virtual_fraction),
    _floor(floor),
    _adapt_probabilities(adapt_probabilities) {
    auto index_map = event_types.index_map();
    if (!index_map.contains("weight")) {
        throw std::invalid_argument("NLOIterationState: the outputs have no weight");
    }
    std::size_t width = 0;
    for (auto& name : value_names) {
        if (!index_map.contains(name)) {
            continue;
        }
        if (name == "virtual_residual") {
            _residual = _value_fields.size();
        }
        auto& shape = event_types.at(name).shape;
        std::size_t size = shape.empty() ? 1 : static_cast<std::size_t>(shape.at(0));
        _value_fields.push_back({index_map.at(name), shape.empty() ? 0 : size});
        width += size;
    }
    _has_virtual = all_or_none(
        index_map, {"virtual", "virtual_features", "evaluated", "virtual_residual"}
    );
    _has_choice =
        all_or_none(index_map, {"fks_index", "configuration_weight", "nbody_weight"});
    if (_has_virtual) {
        _virtual = index_map.at("virtual");
        _virtual_features = index_map.at("virtual_features");
        _evaluated = index_map.at("evaluated");
        _orders = event_types.at("virtual").shape.at(0);
        _features = event_types.at("virtual_features").shape.at(0);
        _coefficients.assign(_orders * _features, 0.);
        _fit_sums.assign((_features + _orders) * _features + _orders + 1, 0.);
        _iteration_fit_sums = _fit_sums;
    }
    if (_has_choice) {
        _configuration_weight = index_map.at("configuration_weight");
        _nbody_weight = index_map.at("nbody_weight");
        _fks_index = index_map.at("fks_index");
        _probabilities.assign(configuration_count, 1. / configuration_count);
    }
    _sums.assign(width, 0.);
    _covariance.assign(width * width, 0.);
    _iteration_sums.assign(width, 0.);
    _iteration_products.assign(width * width, 0.);
    _choice_sums.assign(_probabilities.size(), 0.);
    _choice_counts.assign(_probabilities.size(), 0.);
}

void NLOIterationState::add(const TensorVec& events) {
    std::vector<Tensor> values;
    for (auto [index, width] : _value_fields) {
        values.push_back(events.at(index).cpu());
    }
    // the weight is the first of the sums
    Tensor& weight_tensor = values.at(0);
    std::size_t count = weight_tensor.size(0);
    std::size_t width = _sums.size();
    std::vector<double> point(width);
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t k = 0;
        for (auto [field, tensor] : zip(_value_fields, values)) {
            if (field.second == 0) {
                point[k++] = tensor.view<double, 1>()[i];
            } else {
                auto row = tensor.view<double, 2>()[i];
                for (std::size_t j = 0; j < field.second; ++j) {
                    point[k++] = row[j];
                }
            }
        }
        for (std::size_t a = 0; a < width; ++a) {
            _iteration_sums[a] += point[a];
            for (std::size_t b = 0; b < width; ++b) {
                _iteration_products[a * width + b] += point[a] * point[b];
            }
        }
    }
    if (_has_virtual) {
        Tensor virtual_tensor = events.at(_virtual).cpu();
        Tensor feature_tensor = events.at(_virtual_features).cpu();
        Tensor evaluated_tensor = events.at(_evaluated).cpu();
        auto virtuals = virtual_tensor.view<double, 2>();
        auto features = feature_tensor.view<double, 2>();
        auto evaluated = evaluated_tensor.view<double, 1>();
        auto residuals = values.at(_residual).view<double, 1>();
        for (std::size_t i = 0; i < count; ++i) {
            double residual = residuals[i];
            _residual_sum += residual;
            _residual_square_sum += residual * residual;
            // the first feature is the Born, u = w B with its weight w
            double lo_weight = features[i][0];
            if (evaluated[i] == 0. || lo_weight == 0.) {
                continue;
            }
            // (negative for negative parton densities)
            double scale = 1. / std::abs(lo_weight);
            double* sums = _iteration_fit_sums.data();
            for (std::size_t a = 0; a < _features; ++a) {
                double feature = scale * features[i][a];
                for (std::size_t b = 0; b < _features; ++b) {
                    *sums++ += feature * features[i][b];
                }
            }
            for (std::size_t o = 0; o < _orders; ++o) {
                double value = scale * virtuals[i][o];
                for (std::size_t a = 0; a < _features; ++a) {
                    *sums++ += value * features[i][a];
                }
            }
            for (std::size_t o = 0; o < _orders; ++o) {
                *sums++ += scale * virtuals[i][o] * virtuals[i][o];
            }
            *sums += lo_weight * lo_weight;
        }
    }
    if (_has_choice) {
        Tensor choice_tensor = events.at(_configuration_weight).cpu();
        Tensor index_tensor = events.at(_fks_index).cpu();
        Tensor nbody_tensor = events.at(_nbody_weight).cpu();
        auto weights = weight_tensor.view<double, 1>();
        auto choice_weights = choice_tensor.view<double, 1>();
        auto indices = index_tensor.view<me_int_t, 1>();
        auto nbody = nbody_tensor.view<double, 1>();
        for (std::size_t i = 0; i < count; ++i) {
            // the n+1-body part of the integrand of the configuration, w p_k
            // without the n-body part
            double integrand = (weights[i] - nbody[i]) / choice_weights[i];
            auto index = static_cast<std::size_t>(indices[i]);
            _choice_sums.at(index) += std::abs(integrand);
            _choice_counts.at(index) += 1.;
        }
    }
    _iteration_count += count;
}

void NLOIterationState::end_iteration(const std::vector<ContextPtr>& contexts) {
    if (!_started && !contexts.empty()) {
        read_globals(contexts.at(0));
    }
    _started = true;
    std::size_t n = _iteration_count;
    std::size_t width = _sums.size();
    if (n > 0) {
        _count += n;
        for (std::size_t a = 0; a < width; ++a) {
            _sums[a] += _iteration_sums[a];
            for (std::size_t b = 0; b < width; ++b) {
                _covariance[a * width + b] += _iteration_products[a * width + b] -
                    _iteration_sums[a] * _iteration_sums[b] / n;
            }
        }
        // the standard deviations of the cross section and of the residual
        double mean = _iteration_sums[0] / n;
        double variance = std::max(_iteration_products[0] / n - mean * mean, 0.);
        _iteration_std = std::sqrt(variance);
        if (_has_virtual) {
            double residual_mean = _residual_sum / n;
            double residual_variance =
                std::max(_residual_square_sum / n - residual_mean * residual_mean, 0.);
            double error_total = std::sqrt(variance / n);
            double error_virtual = std::sqrt(residual_variance / n);
            for (std::size_t i = 0; i < _fit_sums.size(); ++i) {
                _fit_sums[i] += _iteration_fit_sums[i];
            }
            double old_residual = fit_residual(_coefficients);
            _coefficients = fit_coefficients();
            if (old_residual > 0.) {
                error_virtual *=
                    std::sqrt(std::min(fit_residual(_coefficients) / old_residual, 1.));
            }
            if (error_total > 0.) {
                double factor = std::clamp(2. * error_virtual / error_total, 0.25, 2.);
                _fraction = std::max(std::min(_fraction * factor, 1.), _min_fraction);
            }
        }
        if (_has_choice) {
            double target_sum = 0.;
            std::vector<double> target(_probabilities.size(), 0.);
            for (std::size_t k = 0; k < target.size(); ++k) {
                if (_choice_counts[k] > 0.) {
                    target[k] = _choice_sums[k] / _choice_counts[k];
                    target_sum += target[k];
                }
            }
            if (_adapt_probabilities && target_sum > 0.) {
                double uniform = 1. / target.size();
                for (std::size_t k = 0; k < target.size(); ++k) {
                    _probabilities[k] =
                        (1. - _floor) * target[k] / target_sum + _floor * uniform;
                }
            }
        }
    }
    _iteration_count = 0;
    std::fill(_iteration_sums.begin(), _iteration_sums.end(), 0.);
    std::fill(_iteration_products.begin(), _iteration_products.end(), 0.);
    _residual_sum = 0.;
    _residual_square_sum = 0.;
    std::fill(_iteration_fit_sums.begin(), _iteration_fit_sums.end(), 0.);
    std::fill(_choice_sums.begin(), _choice_sums.end(), 0.);
    std::fill(_choice_counts.begin(), _choice_counts.end(), 0.);
    for (auto& context : contexts) {
        write_globals(context);
    }
}

std::vector<double> NLOIterationState::virtual_ratios() const {
    std::vector<double> ratios(_orders, 0.);
    if (_has_virtual && _fit_sums[0] > 0.) {
        for (std::size_t o = 0; o < _orders; ++o) {
            ratios[o] = _fit_sums[(_features + o) * _features] / _fit_sums[0];
        }
    }
    return ratios;
}

double NLOIterationState::fit_residual(const std::vector<double>& coefficients) const {
    const double* matrix = _fit_sums.data();
    const double* vectors = matrix + _features * _features;
    const double* squares = vectors + _orders * _features;
    double residual = 0.;
    for (std::size_t o = 0; o < _orders; ++o) {
        const double* c = coefficients.data() + o * _features;
        residual += squares[o];
        for (std::size_t a = 0; a < _features; ++a) {
            double product = 0.;
            for (std::size_t b = 0; b < _features; ++b) {
                product += matrix[a * _features + b] * c[b];
            }
            residual += c[a] * (product - 2. * vectors[o * _features + a]);
        }
    }
    return std::max(residual, 0.);
}

std::vector<double> NLOIterationState::fit_coefficients() const {
    std::size_t n = _features;
    std::vector<double> constant(_orders * n, 0.);
    auto ratios = virtual_ratios();
    for (std::size_t o = 0; o < _orders; ++o) {
        constant[o * n] = ratios[o];
    }
    double points =
        _fit_sums.back() > 0. ? _fit_sums[0] * _fit_sums[0] / _fit_sums.back() : 0.;
    if (points < n + 1.) {
        return constant;
    }
    // the normal equations in features of unit mean square with a ridge, which
    // spares the Born, by the Cholesky decomposition. Features that vanish at all
    // points drop out.
    const double* matrix = _fit_sums.data();
    std::vector<double> norm(n, 0.), factor(n * n, 0.);
    for (std::size_t a = 0; a < n; ++a) {
        double square = matrix[a * n + a];
        norm[a] = square > 0. ? 1. / std::sqrt(square) : 0.;
    }
    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t b = 0; b <= a; ++b) {
            double value = norm[a] * norm[b] * matrix[a * n + b];
            if (a == b) {
                value = norm[a] == 0. ? 1. : value + 1e-12;
                value += a == 0 ? 0. : ridge / points;
            }
            for (std::size_t c = 0; c < b; ++c) {
                value -= factor[a * n + c] * factor[b * n + c];
            }
            if (a != b) {
                factor[a * n + b] = value / factor[b * n + b];
            } else if (value > 0.) {
                factor[a * n + a] = std::sqrt(value);
            } else {
                return constant;
            }
        }
    }
    std::vector<double> fit(_orders * n);
    for (std::size_t o = 0; o < _orders; ++o) {
        const double* vector = matrix + (n + o) * n;
        double* x = fit.data() + o * n;
        for (std::size_t a = 0; a < n; ++a) {
            x[a] = norm[a] * vector[a];
            for (std::size_t c = 0; c < a; ++c) {
                x[a] -= factor[a * n + c] * x[c];
            }
            x[a] /= factor[a * n + a];
        }
        for (std::size_t a = n; a-- > 0;) {
            for (std::size_t c = a + 1; c < n; ++c) {
                x[a] -= factor[c * n + a] * x[c];
            }
            x[a] /= factor[a * n + a];
        }
        for (std::size_t a = 0; a < n; ++a) {
            x[a] *= norm[a];
        }
    }
    // the residual of the fit at other points is larger by about n / points
    bool better = fit_residual(fit) * points < fit_residual(constant) * (points - n);
    return better ? fit : constant;
}

void NLOIterationState::reset() {
    _count = 0;
    std::fill(_sums.begin(), _sums.end(), 0.);
    std::fill(_covariance.begin(), _covariance.end(), 0.);
}

void NLOIterationState::write_globals(ContextPtr context) const {
    auto write = [&](const std::string& name, const std::vector<double>& values) {
        auto global = context->global(name);
        Tensor tensor(DataType::dt_float64, global.shape());
        auto view = tensor.view<double, 2>()[0];
        for (std::size_t i = 0; i < values.size(); ++i) {
            view[i] = values[i];
        }
        global.copy_from(tensor);
    };
    if (_has_choice) {
        write(_probability_name, _probabilities);
    }
    if (_has_virtual) {
        auto coefficients = context->global(_coefficients_name);
        Tensor values(DataType::dt_float64, coefficients.shape());
        auto view = values.view<double, 3>()[0];
        for (std::size_t o = 0; o < _orders; ++o) {
            for (std::size_t a = 0; a < _features; ++a) {
                view[o][a] = _coefficients[o * _features + a];
            }
        }
        coefficients.copy_from(values);
        if (!context->global_exists(coefficient_sums_name())) {
            context->define_global(
                coefficient_sums_name(), DataType::dt_float64, {_fit_sums.size()}
            );
        }
        write(coefficient_sums_name(), _fit_sums);
        auto global = context->global(_fraction_name);
        Tensor tensor(DataType::dt_float64, global.shape());
        tensor.view<double, 1>()[0] = _fraction;
        global.copy_from(tensor);
    }
}

void NLOIterationState::read_globals(ContextPtr context) {
    auto read = [&](const std::string& name, std::vector<double>& values) {
        Tensor tensor = context->global(name).cpu();
        auto view = tensor.view<double, 2>()[0];
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = view[i];
        }
    };
    if (_has_choice) {
        read(_probability_name, _probabilities);
    }
    if (_has_virtual) {
        Tensor values = context->global(_coefficients_name).cpu();
        auto view = values.view<double, 3>()[0];
        for (std::size_t o = 0; o < _orders; ++o) {
            for (std::size_t a = 0; a < _features; ++a) {
                _coefficients[o * _features + a] = view[o][a];
            }
        }
        if (context->global_exists(coefficient_sums_name())) {
            read(coefficient_sums_name(), _fit_sums);
        }
        Tensor tensor = context->global(_fraction_name).cpu();
        _fraction = tensor.view<double, 1>()[0];
    }
}

std::pair<double, double>
NLOIterationState::combination(const std::vector<double>& coefficients) const {
    if (_count == 0) {
        return {0., 0.};
    }
    std::size_t width = _sums.size();
    if (coefficients.size() > width) {
        throw std::invalid_argument(
            std::format(
                "NLOIterationState: {} coefficients for {} sums",
                coefficients.size(),
                width
            )
        );
    }
    double mean = 0., variance = 0.;
    for (std::size_t a = 0; a < coefficients.size(); ++a) {
        mean += coefficients[a] * _sums[a];
        for (std::size_t b = 0; b < coefficients.size(); ++b) {
            variance += coefficients[a] * _covariance[a * width + b] * coefficients[b];
        }
    }
    double count = static_cast<double>(_count);
    return {mean / count, std::sqrt(std::max(variance, 0.)) / count};
}
