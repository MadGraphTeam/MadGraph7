#include "madspace/driver/generator_data.hpp"

#include <algorithm>
#include <cmath>

using namespace madspace;

std::size_t madspace::compute_generation_batch_event_count(
    std::size_t count_target,
    double count_unweighted,
    std::size_t count_requested,
    std::size_t abs_cross_section_count,
    double abs_cross_section_rel_error,
    const GeneratorConfig& config
) {
    double efficiency = count_requested > 0
        ? std::max(
              count_unweighted / static_cast<double>(count_requested),
              1. / count_requested
          )
        : 1.;

    double true_remaining =
        std::max(static_cast<double>(count_target) - count_unweighted, 0.);

    if (true_remaining <= config.finish_remaining_fraction * count_target) {
        return static_cast<std::size_t>(
            std::max(1., std::ceil(true_remaining / efficiency))
        );
    }

    double rel_error =
        abs_cross_section_count > 1 && std::isfinite(abs_cross_section_rel_error)
        ? abs_cross_section_rel_error
        : 1.;

    double target_uncertainty = static_cast<double>(count_target) * rel_error;
    double safe_target = static_cast<double>(count_target) -
        config.batch_overshoot_sigma * target_uncertainty;
    double safe_remaining = std::max(safe_target - count_unweighted, 0.);
    double capped = std::min(
        config.max_batch_fraction * static_cast<double>(count_target), safe_remaining
    );

    return static_cast<std::size_t>(std::max(1., std::ceil(capped / efficiency)));
}

void PlannedWeights::start_batch(double share, std::size_t batch_count) {
    if (batch_count == 0) {
        // dropped before any of it was generated
        _open += _batch;
    } else if (_batch > 0.) {
        _used += _batch;
        _used_count += batch_count;
    }
    _started = true;
    _batch = share >= 1. ? _open : share * _open;
    _open -= _batch;
}

void PlannedWeights::reopen(double keep, std::size_t batch_count) {
    start_batch(0., batch_count);
    _used *= keep;
    _open = 1. - _used;
    if (keep == 0.) {
        _used_count = 0;
    }
}

double PlannedWeights::closing_count(std::size_t batch_count) const {
    double used = _used;
    std::size_t used_count = _used_count;
    if (_batch > 0. && batch_count > 0) {
        used += _batch;
        used_count += batch_count;
    }
    return used > 0. ? std::min(_open / used, 1.) * used_count : 0.;
}

void PlannedIntegral::start_batch(double share) {
    close_batch();
    _weights.start_batch(share, _batch.count());
    _batch.reset();
    _batch_abs.reset();
}

void PlannedIntegral::reopen(double keep) {
    close_batch();
    _weights.reopen(keep, _batch.count());
    _batch.reset();
    _batch_abs.reset();
    _weight *= keep;
    _mean *= keep;
    _error2 *= keep * keep;
    _mean_abs *= keep;
    _error2_abs *= keep * keep;
    if (keep == 0.) {
        _count = 0;
    }
}

void PlannedIntegral::close_batch() {
    if (has_estimate()) {
        auto total = estimate();
        if (_weights.batch() > 0. && _batch.count() > 0) {
            _weight += _weights.batch();
        }
        _mean = total.mean * _weight;
        _error2 = total.variance / total.count * _weight * _weight;
        _mean_abs = total.mean_abs * _weight;
        _error2_abs = total.variance_abs / total.count * _weight * _weight;
        _count = total.count;
    }
}

void PlannedIntegral::add(
    const RunningIntegral& integral, const RunningIntegral& abs_integral
) {
    _batch.merge(integral);
    _batch_abs.merge(abs_integral);
}

IntegralEstimate PlannedIntegral::estimate() const {
    double weight = _weight, mean = _mean, error2 = _error2;
    double mean_abs = _mean_abs, error2_abs = _error2_abs;
    std::size_t count = _count;
    double batch_weight = _weights.batch();
    if (batch_weight > 0. && _batch.count() > 0) {
        double error_factor = batch_weight * batch_weight / _batch.count();
        weight += batch_weight;
        mean += batch_weight * _batch.mean();
        error2 += error_factor * _batch.variance();
        mean_abs += batch_weight * _batch_abs.mean();
        error2_abs += error_factor * _batch_abs.variance();
        count += _batch.count();
    }
    double variance_factor = count / (weight * weight);
    return {
        .mean = mean / weight,
        .variance = error2 * variance_factor,
        .mean_abs = mean_abs / weight,
        .variance_abs = error2_abs * variance_factor,
        .count = count,
    };
}

std::size_t madspace::select_combine_channel_index(
    const std::vector<std::size_t>& cum_counts, std::size_t random_index
) {
    return select_combine_channel(
               cum_counts.begin(),
               cum_counts.end(),
               random_index,
               [](std::size_t cum_count) { return cum_count; }
           ) -
        cum_counts.begin();
}

void madspace::to_json(nlohmann::json& j, const GeneratorStatus& status) {
    j = nlohmann::json{
        {"subprocess", status.subprocess},
        {"name", status.name},
        {"mean", status.mean},
        {"error", status.error},
        {"mean_abs", status.mean_abs},
        {"error_abs", status.error_abs},
        {"rel_std_dev", status.rel_std_dev},
        {"count", status.count},
        {"count_opt", status.count_opt},
        {"count_after_cuts", status.count_after_cuts},
        {"count_after_cuts_opt", status.count_after_cuts_opt},
        {"count_unweighted", status.count_unweighted},
        {"count_target", status.count_target},
        {"iterations", status.iterations},
        {"iters_without_improvement", status.iters_without_improvement},
        {"optimized", status.optimized},
        {"done", status.done},
        {"count_invalid_step_values", status.count_invalid_step_values},
    };
}

void madspace::to_json(nlohmann::json& j, const Histogram& hist) {
    j = nlohmann::json{
        {"name", hist.name},
        {"min", hist.min},
        {"max", hist.max},
        {"bin_values", hist.bin_values},
        {"bin_errors", hist.bin_errors},
    };
}

StepChainResult madspace::evaluate_step_chain(
    double weight0,
    double max_weight0,
    const double* ratios,
    const double* max_weights,
    const std::vector<StepSettings>& steps
) {
    double abs_weight0 = std::abs(weight0);
    double acceptance = std::min(1., abs_weight0 / max_weight0);
    double overweight = std::max(1., abs_weight0 / max_weight0);
    double pending = std::copysign(1., weight0);
    for (std::size_t i = 0; auto& step : steps) {
        pending *= ratios[i];
        if (step.unweight) {
            double unweight_value = overweight * std::abs(pending);
            acceptance *= std::min(1., unweight_value / max_weights[i]);
            overweight = std::max(1., unweight_value / max_weights[i]);
            pending = std::copysign(1., pending);
        }
        ++i;
    }
    return {acceptance, overweight * pending};
}
