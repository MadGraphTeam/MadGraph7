#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "madspace/driver/logger.hpp"
#include "madspace/driver/tensor.hpp"

namespace madspace {

/// Online mean, variance and standard error of a stream of values (Welford's
/// algorithm), used to track the integral estimate during event generation.
class RunningIntegral {
public:
    /// Empty accumulator.
    RunningIntegral() : _mean(0), _var_sum(0), _count(0) {}
    /// Running mean of the pushed values.
    double mean() const { return _mean; }
    /// Running variance of the pushed values.
    double variance() const { return _count > 1 ? _var_sum / (_count - 1) : 0; }
    /// Standard error of @ref mean.
    double error() const { return std::sqrt(variance() / _count); }
    /// @ref error relative to @ref mean.
    double rel_error() const { return error() / mean(); }
    /// Standard deviation of the pushed values relative to @ref mean.
    double rel_std_dev() const { return std::sqrt(variance()) / _mean; }
    /// Number of pushed values.
    std::size_t count() const { return _count; }
    /// Discard every pushed value.
    void reset() {
        _mean = 0;
        _var_sum = 0;
        _count = 0;
    }
    /// Add one more value to the running statistics.
    void push(double value) {
        ++_count;
        if (_count == 1) {
            _mean = value;
            _var_sum = 0;
        } else {
            double mean_diff = value - _mean;
            _mean += mean_diff / _count;
            _var_sum += mean_diff * (value - _mean);
        }
    }
    /// Add all values pushed to `other`.
    void merge(const RunningIntegral& other) {
        if (other._count == 0) {
            return;
        }
        std::size_t count = _count + other._count;
        double mean_diff = other._mean - _mean;
        double other_fraction = static_cast<double>(other._count) / count;
        _var_sum += other._var_sum + mean_diff * mean_diff * _count * other_fraction;
        _mean += mean_diff * other_fraction;
        _count = count;
    }

private:
    double _mean;
    double _var_sum;
    std::size_t _count;
};

/// Signed and absolute integral with their variances.
struct IntegralEstimate {
    /// Integral of the weights.
    double mean;
    /// Variance per point: `variance / count` is the squared error of `mean`.
    double variance;
    /// Integral of the absolute weights.
    double mean_abs;
    /// Like `variance`, for `mean_abs`.
    double variance_abs;
    /// Number of points.
    std::size_t count;
};

/**
 * Weights of a sequence of batches in an average, fixed before each batch is
 * generated, so that the average is unbiased although the number of batches and
 * their sizes depend on the generated points.
 *
 * A channel stops when it has enough unweighted events, so a batch that missed
 * the tail of the weights (low integral, low maximum weight) tends to be the
 * last one, while a batch that found it is followed by others. The last batch
 * and the average over all points are both biased low by this.
 *
 * Here the average is @f$\sum_k a_k I_k@f$, where @f$a_k@f$ is a share of the
 * weight the batches before @f$k@f$ left over, chosen from their results only. The
 * expectation value is that of the @f$I_k@f$ if the weights add up to 1, that is, if
 * generation only stops when they are @ref complete. Later batches get no weight.
 */
class PlannedWeights {
public:
    /// Finish the current batch, which has `batch_count` points, and start one that
    /// gets the fraction `share` of the weight left over so far.
    void start_batch(double share, std::size_t batch_count);
    /// Finish the current batch, which has `batch_count` points, and scale the
    /// weights so far with `keep`, so that the later batches get more. `keep` must
    /// not depend on the generated points.
    void reopen(double keep, std::size_t batch_count);
    /// Whether @ref start_batch was called.
    bool started() const { return _started; }
    /// Whether no weight is left over after the current batch, which has
    /// `batch_count` points. The weight of a batch without points, which was dropped,
    /// is left over as well.
    bool complete(std::size_t batch_count) const {
        return _open == 0. && (_batch == 0. || batch_count > 0);
    }
    /// Weight of the current batch.
    double batch() const { return _batch; }
    /// Weight left over after the current batch, see @ref complete.
    double open(std::size_t batch_count) const {
        return batch_count > 0 ? _open : _open + _batch;
    }
    /// Points needed for the weight left over, if they are to have the same weight
    /// per point as the points so far, and at most as many as there are.
    double closing_count(std::size_t batch_count) const;

private:
    bool _started = false;
    // left for the batches after the current one
    double _open = 1.;
    double _batch = 0.;
    // of the batches before the current one, and their points
    double _used = 0.;
    std::size_t _used_count = 0;
};

/// Integral estimate from batches with @ref PlannedWeights.
class PlannedIntegral {
public:
    /// See @ref PlannedWeights::start_batch.
    void start_batch(double share);
    /// See @ref PlannedWeights::reopen.
    void reopen(double keep);
    /// Add points to the current batch.
    void add(const RunningIntegral& integral, const RunningIntegral& abs_integral);
    /// See @ref PlannedWeights::started.
    bool started() const { return _weights.started(); }
    /// See @ref PlannedWeights::complete.
    bool complete() const { return _weights.complete(_batch.count()); }
    /// Whether points with a nonzero weight were added, see @ref estimate.
    bool has_estimate() const {
        return _weight > 0. || (_weights.batch() > 0. && _batch.count() > 0);
    }
    /// The estimate, normalized to the weights used so far.
    IntegralEstimate estimate() const;
    /// See @ref PlannedWeights::closing_count.
    double closing_count() const { return _weights.closing_count(_batch.count()); }
    /// See @ref PlannedWeights::open.
    double open_weight() const { return _weights.open(_batch.count()); }

private:
    void close_batch();

    PlannedWeights _weights;
    // sums over the batches before the current one
    double _weight = 0.;
    double _mean = 0., _error2 = 0.;
    double _mean_abs = 0., _error2_abs = 0.;
    std::size_t _count = 0;
    RunningIntegral _batch, _batch_abs;
};

/// One binned observable, accumulated during event generation; see @ref
/// ObservableHistograms.
struct Histogram {
    /// Observable name.
    std::string name;
    /// Lower edge of the first bin.
    double min;
    /// Upper edge of the last bin.
    double max;
    /// Weight per bin, including the under/overflow bins.
    std::vector<double> bin_values;
    /// Standard error per bin.
    std::vector<double> bin_errors;
};

/// Histograms averaged over batches with @ref PlannedWeights. With the weights of the
/// @ref PlannedIntegral of the same points, the bins add up to the integral.
class PlannedHistograms {
public:
    /// No histograms.
    PlannedHistograms() = default;
    /// Empty histograms with the names and bins of `histograms`.
    explicit PlannedHistograms(const std::vector<Histogram>& histograms);
    /// See @ref PlannedWeights::start_batch.
    void start_batch(double share);
    /// See @ref PlannedWeights::reopen.
    void reopen(double keep);
    /// Add `count` points to the current batch, with the sums of their weights as
    /// `bin_values` and of their squared weights as `bin_errors`.
    void add(std::size_t count, const std::vector<Histogram>& sums);
    /// Forget the points that @ref estimate returns if no batch has a weight.
    void clear_current();
    /// The means of the bins, with the squared errors as `bin_errors`, normalized to
    /// the weights used so far. With `current`, those of the points since
    /// @ref clear_current instead.
    std::vector<Histogram> estimate(bool current) const;

private:
    // sums over points, see add()
    struct Sums {
        std::size_t count = 0;
        std::vector<Histogram> histograms;
    };
    void close_batch();

    PlannedWeights _weights;
    // sum over the batches before the current one, with squared errors
    double _weight = 0.;
    std::vector<Histogram> _mean;
    Sums _batch, _current;
};

/// Tunable parameters of @ref EventGenerator.
struct GeneratorConfig {
    /// Number of unweighted events to generate.
    std::size_t target_count = 10000;
    /// Damping factor of the VEGAS grid updates; see @ref VegasGridOptimizer.
    double vegas_damping = 0.2;
    /// Whether the survey adapts the probabilities of the discrete samplers
    /// (@ref DiscreteSampler, the flavour and permutation choices) with the
    /// VEGAS grids; see @ref DiscreteOptimizer. Off by default until it is
    /// shown to pay off.
    bool adaptive_discrete = false;
    /// Overweight tolerated when choosing the maximum weight, as a fraction of
    /// the smaller of the target count and `freeze_max_weight_after`.
    double max_overweight_truncation = 0.01;
    /// Expected number of unweighted events after which a channel's maximum
    /// weight estimate is frozen.
    std::size_t freeze_max_weight_after = 10000;
    /// Initial number of events per VEGAS/channel-weight optimization batch.
    std::size_t start_batch_size = 1000;
    /// Largest number of events per optimization batch (the batch size doubles
    /// every iteration up to this value).
    std::size_t max_batch_size = 64000;
    /// Minimum number of VEGAS/channel-weight survey iterations.
    std::size_t survey_min_iters = 3;
    /// Maximum number of survey iterations.
    std::size_t survey_max_iters = 4;
    /// Target relative precision of the survey's integral estimate.
    double survey_target_precision = 0.1;
    /// Number of consecutive non-improving iterations tolerated before the
    /// survey stops optimizing.
    std::size_t optimization_patience = 3;
    /// An iteration counts as progress for `optimization_patience` if the relative
    /// standard deviation falls below this fraction of its best value so far.
    double optimization_threshold = 0.99;
    /// Number of events per job on a CPU device.
    std::size_t cpu_batch_size = 1000;
    /// Number of events per job on a GPU device.
    std::size_t gpu_batch_size = 64000;
    /// Progress-reporting verbosity.
    Verbosity verbosity = Verbosity::silent;
    /// Not read by the C++ generator.
    bool write_live_data = false;
    /// Thread count used to combine per-channel event files; `-1` for the
    /// hardware concurrency.
    int combine_thread_count = -1;
    /// A job repeats its batch until this fraction of its requested events
    /// pass the cuts.
    double cut_efficiency_threshold = 0.7;
    /// Maximum number of repetitions per job to reach `cut_efficiency_threshold`
    /// before an error is raised.
    std::size_t max_cut_repetitions = 100;
    /// Fraction of the target count below which the generator switches to
    /// finishing up the remaining events.
    double finish_remaining_fraction = 0.05;
    /// Largest fraction of the target count schedulable in a single batch.
    double max_batch_fraction = 0.6;
    /// Number of standard deviations of headroom added when sizing a batch,
    /// to avoid overshooting the target count.
    double batch_overshoot_sigma = 1.0;
    /// During the VEGAS iterations, the integral estimate plans for this multiple of
    /// the points expected to be needed for the target count, see
    /// @ref PlannedIntegral. If a channel needs more than planned, the points beyond
    /// do not improve its integral; if it needs fewer, a closing batch follows.
    double integral_reserve = 1.2;
    /// Size of the closing batch, relative to @ref PlannedIntegral::closing_count.
    /// The other batches do not get more weight per point than it either. The batch is
    /// larger if a channel reached `survey_target_precision` in optional iterations
    /// (`survey_max_iters` > `survey_min_iters`) and would lose it otherwise.
    double integral_closing_fraction = 0.25;
    /// MLM merging: write the event's hardest scale as the pt_clust of the
    /// outgoing particles that are not light partons; see
    /// @ref apply_mlm_hardest_shower_scale. When false and
    /// `mlm_collider_energy` is set, they get the collider energy instead
    /// (@ref apply_mlm_collider_shower_scale); when false and it is not, they
    /// keep the core-process scale the clustering gives them.
    bool mlm_hardest_shower_scale = false;
    /// The collider energy, the pt_clust the MLM clustering gives a light
    /// parton it assigned no clustering scale to.
    double mlm_collider_energy = 0.;
    /// Heaviest quark flavour that is a light jet, Pythia8's JetMatching:nQmatch.
    int mlm_max_jet_flavor = 4;
};

/// Settings of a re- or unweighting step after the first unweighting, as far
/// as the channels need them; see @ref WeightingStep.
struct StepSettings {
    /// Unweighting step if true, reweighting step otherwise.
    bool unweight = true;
    /// See @ref GeneratorConfig::max_overweight_truncation.
    double max_overweight_truncation = 0.01;
    /// See @ref GeneratorConfig::freeze_max_weight_after.
    std::size_t freeze_max_weight_after = 10000;
    /// Whether the step returns the ratio instead of the matrix element.
    bool ratio = false;
};

/// Result of @ref evaluate_step_chain.
struct StepChainResult {
    /// Probability that the event is accepted by all steps.
    double acceptance;
    /// Signed weight of the event after all steps, in units of the product of
    /// the maximum weights of the first unweighting and the unweighting steps.
    double weight;
};

/**
 * Acceptance probability and weight of an event after the first unweighting and
 * the re- and unweighting steps that follow.
 *
 * The first step accepts the event with probability
 * @f$\min(1, |w_0| / m_0)@f$ and carries the overweight factor
 * @f$o_0 = \max(1, |w_0| / m_0)@f$. Each reweighting step multiplies the weight
 * by its ratio @f$r_k@f$. Each unweighting step unweights
 * @f$u_k = o \prod r@f$, the overweight factor of the last unweighting step
 * times the ratios since, with probability @f$\min(1, u_k / m_k)@f$, and carries
 * @f$o_k = \max(1, u_k / m_k)@f$. Raising any maximum weight only lowers the
 * acceptance, so the events can be unweighted again with larger maxima.
 *
 * @param weight0      The stored weight of the first step, @f$\max(|w_0|, m)@f$
 *                     with the sign of @f$w_0@f$, for a maximum @f$m \le m_0@f$.
 * @param max_weight0  The maximum weight @f$m_0@f$ of the first step.
 * @param ratios       The ratios @f$r_k@f$ of the steps.
 * @param max_weights  The maximum weights @f$m_k@f$ of the steps, ignored for
 *                     reweighting steps.
 * @param steps        The steps.
 */
StepChainResult evaluate_step_chain(
    double weight0,
    double max_weight0,
    const double* ratios,
    const double* max_weights,
    const std::vector<StepSettings>& steps
);

/**
 * Number of events to schedule in the next generation batch.
 *
 * If close to finishing, returns the remaining count divided by the
 * unweighting efficiency. Otherwise selects a count safely below the target
 * using the integration uncertainty, capped by @p config's
 * `max_batch_fraction` of the target.
 *
 * @param count_target                 Total unweighted events wanted.
 * @param count_unweighted             Unweighted events generated so far.
 * @param count_requested              Weighted events requested so far, counting
 *                                     each job at its nominal batch size.
 * @param abs_cross_section_count      Events behind the current cross-section
 *                                     estimate.
 * @param abs_cross_section_rel_error  Relative error of that estimate.
 * @param config                       Generator configuration.
 */
std::size_t compute_generation_batch_event_count(
    std::size_t count_target,
    double count_unweighted,
    std::size_t count_requested,
    std::size_t abs_cross_section_count,
    double abs_cross_section_rel_error,
    const GeneratorConfig& config
);

/// Picks the channel owning `random_index` from per-channel cumulative event
/// counts: the first whose cumulative count is strictly greater. Lower-bound
/// (`>=`) semantics would hand `random_index == 0` to the first channel even
/// with its share spent, and the caller's decrement of a zero share wraps.
template <typename It, typename Proj>
It select_combine_channel(It first, It last, std::size_t random_index, Proj cum_count) {
    return std::upper_bound(
        first,
        last,
        random_index,
        [&cum_count](std::size_t index, const auto& channel) {
            return index < cum_count(channel);
        }
    );
}

/// `select_combine_channel()` over a plain cumulative-count vector, for
/// testing. Returns `cum_counts.size()` if `random_index` is out of range,
/// i.e. not below the total.
std::size_t select_combine_channel_index(
    const std::vector<std::size_t>& cum_counts, std::size_t random_index
);

/// Progress snapshot of one subprocess's @ref EventGenerator run.
struct GeneratorStatus {
    /// Index of the subprocess.
    std::size_t subprocess;
    /// Name of the subprocess.
    std::string name;
    /// Cross-section estimate: the average of the weights over all batches, see
    /// @ref PlannedIntegral, times the ratios of the weighting steps.
    double mean;
    /// Standard error of @ref mean.
    double error;
    /// Like @ref mean, for `|weight|`.
    double mean_abs;
    /// Standard error of @ref mean_abs.
    double error_abs;
    /// Relative standard deviation of the absolute weights since the last reset of
    /// the event files, i.e. not of all points behind @ref mean.
    double rel_std_dev;
    /// Weighted events generated so far.
    std::size_t count;
    /// Weighted events generated since the last reset of the event files.
    std::size_t count_opt;
    /// Weighted events surviving cuts.
    std::size_t count_after_cuts;
    /// Weighted events surviving cuts since the last reset of the event files.
    std::size_t count_after_cuts_opt;
    /// Unweighted events generated so far.
    double count_unweighted;
    /// Target unweighted event count; see @ref GeneratorConfig::target_count.
    std::size_t count_target;
    /// Number of optimization iterations run.
    std::size_t iterations;
    /// Number of optimization iterations in a row without enough improvement;
    /// the channel counts as optimized when this reaches
    /// @ref GeneratorConfig::optimization_patience.
    std::size_t iters_without_improvement;
    /// Whether the survey/optimization phase has finished.
    bool optimized;
    /// Whether generation of this subprocess is complete.
    bool done;
    /// Events given the weight 0 by a weighting step, because their matrix
    /// element ratio was not finite or the earlier matrix element was 0.
    std::size_t count_invalid_step_values = 0;
};

// Pending-work entry of EventGenerator::_ready_jobs, before start_jobs() has decided
// which context and how many sub-jobs to create from it.
struct ReadyJob {
    std::size_t channel_index;
    bool unweight;
    // VEGAS batch: fixed size, dispatched in one go by start_jobs().
    // Generation batch: events not yet dispatched; start_jobs() decrements it as it
    // creates sub-jobs, one device batch per visit.
    std::size_t batch_event_count;
    bool is_vegas_batch = false;
};

struct GeneratorBatchJob {
    std::size_t channel_index;
    bool unweight;
    // Copied from the originating ReadyJob. For a VEGAS batch, this is the fixed
    // total, read by start_job() and the done_event_count accounting in survey().
    // Not read for generation sub-jobs, which always request a full device batch.
    std::size_t batch_event_count;
    // Total jobs (generate plus unweight stages) the VEGAS batch was split into;
    // compared against the channel job count to detect its first committed job.
    // Not meaningful for generation batches.
    std::size_t split_job_count;
    Tensor weights;
    // per-event bias, empty without a custom bias
    Tensor biases;
    TensorVec events;
    TensorVec unweighted_events;
    TensorVec hists;
    TensorVec vegas_hist;
    TensorVec discrete_hist;
    std::size_t context_index;
    std::size_t job_id;
    double max_weight;
    // target count of the channel when max_weight was taken
    std::size_t count_target = 0;
    // Top-level seed plus job identity, used to derive this job's DerivedSeed(s)
    // independently for generate vs unweight (see start_job()/submit_unweight_job()).
    std::optional<std::uint64_t> rng_seed;
    // Per-channel dispatch sequence, assigned in start_job().
    std::size_t rng_job_index = 0;
    bool rng_is_survey = false;
    std::size_t rng_survey_pass = 0;
    // True for an optimization batch (dispatched at once, shrunk to fit by
    // start_job()), false for a generation batch (device-sized sub-jobs).
    bool is_vegas_batch = false;
    // Nominal batch size start_job() requested; the job generates more raw points
    // when it repeats batches to get enough of them past the cuts.
    std::size_t requested_event_count = 0;
    // With re- and unweighting steps: unweighted_events stay on the device and
    // these are their weights, matrix elements and biases on the CPU
    TensorVec step_host;
};

void to_json(nlohmann::json& j, const GeneratorStatus& status);
void to_json(nlohmann::json& j, const Histogram& hist);

} // namespace madspace
