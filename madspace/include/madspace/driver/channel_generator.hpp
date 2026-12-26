#pragma once

#include <array>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "madspace/driver/generator_data.hpp"

#include "madspace/compgraphs.hpp"
#include "madspace/driver/backend.hpp"
#include "madspace/driver/discrete_optimizer.hpp"
#include "madspace/driver/generator_data.hpp"
#include "madspace/driver/io.hpp"
#include "madspace/driver/random.hpp"
#include "madspace/driver/vegas_optimizer.hpp"
#include "madspace/phasespace.hpp"

namespace madspace {

/**
 * Sums over the events that entered a weighting step, for the ratio estimate of
 * the step, see @ref ratio. Weights are absolute: the weight an event carries
 * is its expected contribution to the integral, so that events of jobs with
 * different maximum weights can be added.
 */
struct StepSums {
    std::size_t n = 0;
    /// Weight when entering the step.
    double a = 0., aa = 0.;
    /// Absolute weight after the ratio of the step, and its product with `a`.
    double b = 0., ab = 0., bb = 0.;
    /// Signed weight after the ratio, with the bias divided out, and its
    /// product with `a`.
    double sb = 0., a_sb = 0., sb2 = 0.;
    /// Weight after the ratio relative to the maximum of the last unweighting,
    /// the weight that an unweighting step unweights, and its square.
    double u = 0., u2 = 0.;

    void operator+=(const StepSums& other) {
        n += other.n;
        a += other.a;
        aa += other.aa;
        b += other.b;
        ab += other.ab;
        bb += other.bb;
        sb += other.sb;
        a_sb += other.a_sb;
        sb2 += other.sb2;
        u += other.u;
        u2 += other.u2;
    }
    /// Add `other` with all weights scaled by `factor`.
    void add_scaled(const StepSums& other, double factor) {
        double factor2 = factor * factor;
        n += other.n;
        a += factor * other.a;
        aa += factor2 * other.aa;
        b += factor * other.b;
        ab += factor2 * other.ab;
        bb += factor2 * other.bb;
        sb += factor * other.sb;
        a_sb += factor2 * other.a_sb;
        sb2 += factor2 * other.sb2;
        u += factor * other.u;
        u2 += factor2 * other.u2;
    }
    /// Relative standard deviation of the weight after the step, in units of
    /// the maximum of the last unweighting. NaN with fewer than two events.
    double weight_rsd() const {
        if (n < 2 || !(u > 0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double mean = u / n;
        double variance = std::max(0., u2 / n - mean * mean) * n / (n - 1);
        return std::sqrt(variance) / mean;
    }
    /// The ratio of the weight after to the weight before the step, averaged
    /// with the weights before the step, and the variance of that estimate.
    /// NaN with fewer than two events.
    std::pair<double, double> ratio(bool with_sign) const {
        if (n < 2 || !(a > 0)) {
            double nan = std::numeric_limits<double>::quiet_NaN();
            return {nan, nan};
        }
        double num = with_sign ? sb : b;
        double cross = with_sign ? a_sb : ab;
        double num2 = with_sign ? sb2 : bb;
        double r = num / a;
        double residual = std::max(0., num2 - 2 * r * cross + r * r * aa);
        return {r, static_cast<double>(n) / (n - 1) * residual / (a * a)};
    }
};

/// Events of one job that passed all re- and unweighting steps, see
/// @ref WeightingPipeline.
struct StepEvents {
    /// Index of the channel.
    std::size_t channel_index;
    /// Id of the generation job of the events.
    std::size_t job_id;
    /// The events on the CPU, as returned by the unweighter.
    TensorVec events;
    /// The weights of the first step.
    std::vector<double> weights;
    /// The maximum weight of the first step they were unweighted with.
    double max_weight;
    /// Per step, the ratios of the matrix elements.
    std::vector<std::vector<double>> ratios;
    /// Per step, the maximum weight they were unweighted with.
    std::vector<double> max_weights;
    /// The biases of the events, empty without.
    std::vector<double> biases;
    /// Number of points generated for these events.
    std::size_t generated_count;
    /// Number of those points that passed the cuts.
    std::size_t generated_count_after_cuts = 0;
    /// Per step, the sums over the events that entered it.
    std::vector<StepSums> sums;
};

/// Number of generated points behind events that went through all steps.
struct StepIntegral {
    std::size_t count = 0;
    std::size_t count_after_cuts = 0;
    /// Per step, the sums over the events that entered it.
    std::vector<StepSums> sums;
};

/// The sums of the weighting steps, averaged over batches with @ref PlannedWeights.
/// The steps change the number of unweighted events as well, so their ratios need
/// the same treatment as the integral of the first step.
class PlannedStepSums {
public:
    /// See @ref PlannedWeights::start_batch.
    void start_batch(double share);
    /// See @ref PlannedWeights::reopen.
    void reopen(double keep);
    /// Add finished events to the current batch.
    void add(const StepIntegral& integral);
    /// See @ref PlannedWeights::complete.
    bool complete() const { return _weights.complete(_batch.count); }
    /// See @ref PlannedWeights::closing_count.
    double closing_count() const { return _weights.closing_count(_batch.count); }
    /// Per step, the sums per generated point. Empty if no points with a nonzero
    /// weight were added.
    std::vector<StepSums> estimate() const;

private:
    PlannedWeights _weights;
    std::vector<StepSums> _sums;
    StepIntegral _batch;
};

/// Statistics of one weighting step of a channel.
struct StepStatistics {
    bool unweight;
    /// Events that entered and passed the step, counted as if the current
    /// maximum weights had been used all along.
    double entered, passed;
    StepSums sums;
};

/**
 * Event generation and integration for one integration channel.
 *
 * Owns one channel's compiled integrand, unweighter and (optional)
 * histogram runtimes, one set per @ref Context passed to the constructor, and
 * runs its survey, VEGAS/channel-weight optimization and unweighting.
 * @ref EventGenerator coordinates one `ChannelEventGenerator` per channel of a
 * subprocess.
 */
class ChannelEventGenerator {
public:
    /// Reconstruct a generator previously written with @ref save. Creates new,
    /// empty `event_file` and `weight_file`.
    static ChannelEventGenerator load(
        const std::string& channel_file,
        const std::vector<ContextPtr>& contexts,
        const std::string& event_file,
        const std::string& weight_file,
        const GeneratorConfig& config
    );
    /// Like @ref load, from the JSON text produced by @ref to_json instead of
    /// a file.
    static ChannelEventGenerator load_json(
        const std::string& channel_json,
        const std::vector<ContextPtr>& contexts,
        const std::string& event_file,
        const std::string& weight_file,
        const GeneratorConfig& config
    );

    /**
     * @param contexts          One context per device to run on.
     * @param integrand         The channel's compiled integrand.
     * @param event_file        Path of the event file; empty for no file.
     * @param weight_file       Path of the file with the per-event weights, which
     *                          @ref unweight_file unweights in place; empty for
     *                          no file.
     * @param config            Generator configuration.
     * @param subprocess_index  Index of the owning subprocess.
     * @param name              Human-readable channel name.
     * @param histograms        Optional observable histograms filled
     *                          alongside integration.
     */
    ChannelEventGenerator(
        const std::vector<ContextPtr>& contexts,
        const Integrand& integrand,
        const std::string& event_file,
        const std::string& weight_file,
        const GeneratorConfig& config,
        std::size_t subprocess_index,
        const std::string& name,
        const std::optional<ObservableHistograms>& histograms
    );
    ChannelEventGenerator(ChannelEventGenerator&&) = default;
    ChannelEventGenerator& operator=(ChannelEventGenerator&&) = default;
    ChannelEventGenerator(const ChannelEventGenerator&) = delete;
    ChannelEventGenerator& operator=(const ChannelEventGenerator&) = delete;

    /// Current progress snapshot.
    const GeneratorStatus& status() const { return _status; }
    /// Mean weight since the last reset of the event files.
    const RunningIntegral& cross_section() const { return _cross_section; }
    /// Mean absolute weight since the last reset of the event files.
    const RunningIntegral& abs_cross_section() const { return _abs_cross_section; }
    /// Weighted events requested since the last reset of `count_opt`, counting
    /// each job at its nominal batch size rather than its raw point count.
    std::size_t count_requested_opt() const { return _count_requested_opt; }
    /// The observable histograms, if any were requested, as the mean weight per bin
    /// with the squared errors as `bin_errors`. They add up to
    /// @ref first_step_integral.
    std::vector<Histogram> histograms() const {
        return _histograms.estimate(uses_current_integral());
    }
    /// The event file. Throws if the channel was created without one.
    EventFile& event_file();
    /// The file with the per-event weights. Throws if the channel was created
    /// without one.
    EventFile& weight_file();
    /// Number of particles per event.
    std::size_t particle_count() const { return _particle_count; }
    /// Current maximum-weight estimate, used for unweighting.
    double max_weight() const { return _max_weight; }
    /// Whether the maximum weight was fixed with @ref set_fixed_max_weight.
    bool max_weight_fixed() const { return _max_weight_fixed; }
    /// Use `max_weight` for unweighting from now on, instead of estimating it
    /// from the generated events. Must be positive.
    void set_fixed_max_weight(double max_weight);
    /// Set the integral of the absolute weights known from an earlier run, with
    /// its standard error and number of points. All must be positive.
    void set_abs_integral_prior(double mean, double error, std::size_t count);
    /// Whether @ref set_abs_integral_prior was called.
    bool has_abs_integral_prior() const { return _abs_integral_prior.has_value(); }
    /// Set the integral of the absolute weights and the unweighting efficiency to
    /// expect, both positive or 0 if not known, e.g. from an earlier run. They only
    /// serve to plan the first batch and do not enter the results.
    void set_expected(double abs_integral, double efficiency);
    /// The integral of the absolute weights to expect: the estimate of this run,
    /// before its first batch the value from @ref set_expected.
    double expected_abs_integral() const;
    /// Unweighted events to expect per requested point: from the points since the
    /// last reset of the event files, before the first batch the value from
    /// @ref set_expected. 0 if not known.
    double expected_efficiency() const;
    /// Set the signed integral known from an earlier run, with its standard error.
    void set_integral_prior(double mean, double error);
    /// Whether an absolute-integral prior is set and this run has too few samples
    /// (fewer than two, or no usable error) for an estimate of its own.
    bool uses_integral_prior(bool final_step = true) const;
    /// The prior of the signed integral as (mean, standard error), or of the
    /// absolute one if no signed prior was set.
    std::pair<double, double> integral_prior() const;
    /// The prior of the integral of the absolute weights as (mean, standard error).
    std::pair<double, double> abs_integral_prior() const {
        return *_abs_integral_prior;
    }
    /// The integral of the absolute weights: the mean of this run, combined
    /// with the prior (if any) weighted by the numbers of points. Not by the
    /// inverse variances: a run that missed the tail of the weights has a low
    /// integral and a low error, which biases such an average low. Used to share
    /// the events between channels. With `final_step`, the integral after the
    /// weighting steps, see @ref result_integral, otherwise of the first step.
    double abs_integral_estimate(bool final_step = true) const;
    /// Current generation batch size.
    std::size_t batch_size() const { return _batch_size; }
    /// Whether a VEGAS grid or channel-weight optimization pass is still
    /// pending.
    bool needs_optimization() const {
        return (_vegas_optimizer || _discrete_optimizer) && !_status.optimized;
    }
    /// Set the target unweighted event count; unless `tighten_max_weight` is
    /// false, a smaller target tightens the maximum-weight estimate to the
    /// smaller truncation budget.
    void set_target_count(std::size_t target_count, bool tighten_max_weight = true);
    /// The unweighted event count @ref set_target_count with `target_count`
    /// would leave: a smaller target can raise the maximum weight, which
    /// accepts proportionally fewer events. Only the first maximum is taken
    /// into account, not those of the weighting steps.
    double count_after_target(std::size_t target_count) const;
    /// Names of the compute-graph globals this channel's integrand reads.
    const std::unordered_set<std::string>& used_globals() const {
        return _used_globals;
    }
    /// Extra `EventRecord` layout flags this channel's events carry.
    int event_layout_extra_flags() const { return _event_layout_extra_flags; }
    /// Extra `ParticleRecord` layout flags this channel's events carry.
    int particle_layout_extra_flags() const { return _particle_layout_extra_flags; }
    /// Layout of @ref event_file.
    const DataLayout& event_file_layout() const { return _event_file_layout; }
    /// Layout of @ref weight_file.
    const DataLayout& weight_layout() const {
        return _step_settings.empty() ? weight_file_layout : step_weight_file_layout;
    }
    /// Records per event in @ref weight_file, none without steps.
    std::size_t weight_record_count() const {
        return _step_settings.empty() ? 0 : _step_settings.size() + 1;
    }
    /// Types of the unweighted events, the integrand outputs before `random`.
    const NamedVector<Type>& event_types() const { return _event_types; }
    /// Whether the matrix element of the integrand returns the color, helicity
    /// and diagram index, in this order.
    const std::array<bool, 3>& provided_indices() const { return _provided_indices; }

    /// Integral of the final weights: after the last re- or unweighting step,
    /// or the weights of the integrand without steps. With steps, it is the
    /// integral of the first step times the ratios of the steps, each averaged
    /// over the events that entered the step. With steps, but fewer than two
    /// events in one of them yet, the integral of the first step. The errors
    /// assume that the estimates of the first step and of the steps are
    /// independent.
    IntegralEstimate result_integral() const;
    /// The integral of the first step, see @ref PlannedIntegral. If the batches with a
    /// planned weight only had zeros so far and the integral is not complete, the average
    /// over the points since the last reset of the event files.
    IntegralEstimate first_step_integral() const;
    /// Whether the weights since the last reset of the event files are finite.
    bool weights_finite() const;
    /// Whether generation may stop without biasing the integral, see
    /// @ref PlannedIntegral. A channel that was not sampled needs an integral from an
    /// earlier run for that.
    bool integral_complete() const {
        if (!_integral.started()) {
            return has_abs_integral_prior();
        }
        return _integral.complete() &&
            (_step_settings.empty() || _planned_step_sums.complete());
    }
    /// Let the coming batches contribute to an integral that may be complete
    /// already, see @ref PlannedWeights::reopen. To be called when more points than
    /// planned are needed for a reason that does not depend on the weights.
    void reopen_integral(double keep) {
        _integral.reopen(keep);
        _histograms.reopen(keep);
        _planned_step_sums.reopen(keep);
    }
    /// Fix the weight in the integral of a VEGAS batch of `batch_count` points,
    /// before it is started. `later_batches` are the sizes of all batches that may
    /// follow whatever the number of events. With `unweight`, its events go through
    /// the weighting steps. Unless `update_plan`, the points planned for the target
    /// count stay those of the first batch that had a weight, so that the relative
    /// weights of the batches only depend on their sizes.
    void plan_vegas_batch(
        std::size_t batch_count,
        const std::vector<std::size_t>& later_batches,
        bool unweight,
        bool update_plan
    );
    /// Relative error of the absolute @ref first_step_integral.
    double first_step_rel_error() const;
    /// Fix the weight in the integral of a generation batch of `batch_count` points,
    /// before it is started.
    void plan_generation_batch(std::size_t batch_count);
    /// Size of the batch that completes the integral of a channel that has enough
    /// events already.
    std::size_t closing_batch_count() const;

    /// Set the re- and unweighting steps after the unweighting of this channel,
    /// see @ref WeightingStep. Their events are generated by the
    /// @ref EventGenerator, before any events of this channel.
    void set_weighting_steps(const std::vector<StepSettings>& steps);
    /// The re- and unweighting steps.
    const std::vector<StepSettings>& weighting_steps() const { return _step_settings; }
    /// Replace @ref GeneratorConfig::max_overweight_truncation and
    /// @ref GeneratorConfig::freeze_max_weight_after of the first unweighting,
    /// where set.
    void set_first_pass_settings(
        std::optional<double> max_overweight_truncation,
        std::optional<std::size_t> freeze_max_weight_after
    );
    /// The truncation of the first unweighting, see
    /// @ref GeneratorConfig::max_overweight_truncation.
    double max_overweight_truncation() const {
        return _config.max_overweight_truncation;
    }
    /// The freeze count of the first unweighting, see
    /// @ref GeneratorConfig::freeze_max_weight_after.
    std::size_t freeze_max_weight_after() const {
        return _config.freeze_max_weight_after;
    }
    /// The freeze count set with @ref set_first_pass_settings, if any.
    std::optional<std::size_t> first_pass_freeze_max_weight_after() const {
        return _first_pass_freeze_max_weight_after;
    }
    /// Maximum weight of step `step`, counted from 1.
    double step_max_weight(std::size_t step) const {
        return _step_states.at(step - 1).max_weight;
    }
    /// Whether the maximum weights of all unweighting steps are fixed.
    bool step_max_weights_fixed() const {
        for (auto [state, settings] : zip(_step_states, _step_settings)) {
            if (settings.unweight && !state.max_weight_fixed) {
                return false;
            }
        }
        return true;
    }
    /// Fix the maximum weight of step `step`, like @ref set_fixed_max_weight.
    void set_fixed_step_max_weight(std::size_t step, double max_weight);
    /// Update the maximum weight of step `step` from the values it unweights,
    /// with the truncation budget for `count_target` events.
    void update_step_max_weight(
        std::size_t step, const std::vector<double>& values, std::size_t count_target
    );
    /// Count `count` events given the weight 0 by a step, see
    /// @ref GeneratorStatus::count_invalid_step_values.
    void add_invalid_step_values(std::size_t count) {
        _status.count_invalid_step_values += count;
    }
    /// Apply the truncation budget of the current target count to the maxima
    /// of the steps, which are updated with the target count of each job. Like
    /// @ref set_target_count for the first maximum.
    void apply_step_truncation_budgets();
    /// Record that `entered` events went into step `step` and `passed` came
    /// out. The events passed the earlier unweightings with the maxima
    /// `max_weight` (first step) and `max_weights` (the steps before). The
    /// integral is not changed, see @ref add_step_integral.
    void add_step_statistics(
        std::size_t step,
        std::size_t entered,
        std::size_t passed,
        double max_weight,
        const std::vector<double>& max_weights
    );
    /// Statistics of each step, in order.
    std::vector<StepStatistics> step_statistics() const;
    /// Events accepted by the first unweighting, counted as if the current
    /// maximum weight had been used all along.
    double first_step_count() const { return _first_step_count; }
    /// Generated points behind the final events counted in
    /// @ref GeneratorStatus::count_unweighted. With steps, only the points of
    /// jobs whose events went through all steps, so that the quotient is not
    /// distorted by jobs still in the steps.
    double count_opt_completed() const {
        return _step_settings.empty() ? _status.count_opt : _completed.count;
    }
    /// Like @ref count_opt_completed, for the points after the cuts.
    double count_after_cuts_opt_completed() const {
        return _step_settings.empty()
            ? _status.count_after_cuts_opt
            : _completed.count_after_cuts;
    }
    /// Count `count` events accepted by the first unweighting with
    /// `job_max_weight`, with steps.
    void add_first_step_events(std::size_t count, double job_max_weight);
    /// Incremented whenever the events are cleared, so that events still in the
    /// steps can be discarded.
    std::size_t event_epoch() const { return _event_epoch; }
    /// Write events that passed all steps and add them to the integral.
    void write_step_events(const StepEvents& step_events);
    /// The contribution of `step_events` to the integral of the final weights.
    StepIntegral step_integral(const StepEvents& step_events) const;
    /// Add the generated points and the step sums of finished events to the
    /// integral of the final weights.
    void add_step_integral(const StepIntegral& integral);
    /// Pack `step_events` into an event buffer and a weight buffer (layouts
    /// @ref event_file_layout and @ref weight_layout).
    void fill_step_buffers(
        const StepEvents& step_events,
        EventBuffer& event_buffer,
        EventBuffer& weight_buffer
    ) const;
    /// Signed weight of event `index` of a buffer read from @ref weight_file,
    /// in units of the maximum weights, 0 for an event rejected by a step.
    double unweighted_weight(EventBuffer& weight_buffer, std::size_t index) const;

    /// Unweight @ref weight_file in place with the current maximum weight: weights
    /// of rejected events are set to zero. Uses `rand_gen`.
    void unweight_file(MixMaxRandom& rand_gen);
    /// Accumulate `job`'s weights into @ref cross_section, the status and the
    /// optimizer and histogram data.
    void integrate(const GeneratorBatchJob& job);
    /// Update the VEGAS grid and channel-weight optimizers from the data
    /// accumulated by @ref integrate, and update the optimization status.
    void optimize_vegas(const GeneratorBatchJob& job);
    /// Sum of |weight| / max_weight over the first `event_count` nonzero weights
    /// of @ref weight_file.
    double channel_weight_sum(std::size_t event_count);
    /// Dispatch `job` (a survey or generation batch) onto the thread pool,
    /// seeded from `seed`.
    void start_job(
        GeneratorBatchJob& job,
        ResultQueue& result_queue,
        std::optional<std::uint64_t> seed,
        bool is_survey,
        std::size_t survey_pass
    );
    /// Snapshot @ref max_weight into `job.max_weight`, at a fixed point
    /// independent of when @ref submit_unweight_job actually dispatches it.
    void prepare_unweight_job(GeneratorBatchJob& job) const;
    /// Submit `job`'s unweighting to the thread pool of its own generation
    /// context (required on GPU: unweighting does a device-to-host copy).
    void submit_unweight_job(GeneratorBatchJob& job, ResultQueue& result_queue);
    /// @ref prepare_unweight_job followed by @ref submit_unweight_job.
    void start_unweight_job(GeneratorBatchJob& job, ResultQueue& result_queue);
    /// Size of the next VEGAS/channel-weight optimization batch.
    std::size_t next_vegas_batch_size();
    /// Discard the accumulated events and weights, and reset the integral, the
    /// event counts and (unless fixed) the maximum weight.
    void clear_events();
    /// Update @ref max_weight from a batch of `weights`, which are unweighted
    /// later if `unweight` is true.
    void update_max_weight(Tensor weights, bool unweight);
    /// Append `unweighted_events` to @ref event_file, recording
    /// `job_max_weight`.
    void write_events(const TensorVec& unweighted_events, double job_max_weight);
    /// Pack `unweighted_events` into `event_buffer` (layout @ref
    /// event_file_layout) and their weights into `weight_buffer` (layout
    /// `weight_file_layout`), resizing both.
    void fill_event_buffers(
        const TensorVec& unweighted_events,
        EventBuffer& event_buffer,
        EventBuffer& weight_buffer
    ) const;
    /// Serialize this generator's state to `file_name`; see @ref load.
    void save(const std::string& file_name) const;
    /// The JSON text that @ref save writes; see @ref load_json. It has the values
    /// for @ref set_expected. With
    /// `include_estimates`, the current maximum weight and, if there are at least
    /// two samples, the integrals (signed and absolute) are stored as well.
    /// @ref load_json then keeps the maximum weight fixed and uses the
    /// integrals as priors, see @ref abs_integral_estimate.
    std::string to_json(bool include_estimates = false) const;

private:
    struct StepState {
        double max_weight = 0.;
        bool max_weight_fixed = false;
        std::vector<double> large_weights;
        double count_accepted = 0.;
        // the events that entered the step, see count_accepted
        double count_entered = 0.;
        StepSums sums;
        // like _freeze_count, the expected accepted events of this step alone
        double freeze_count = 0.;
    };

    // The maximum weight to expect once the target count is reached. It still grows
    // until then, as the truncation budget is that of all events.
    double final_max_weight() const;
    // Points still needed for the target count if `count_unweighted` events are
    // kept, infinite if the unweighting efficiency is not known.
    double remaining_point_count(double count_unweighted) const;
    // the points since the last reset of the event files
    IntegralEstimate current_integral() const;
    // see first_step_integral()
    bool uses_current_integral() const;
    // Fix the weight of the next batch.
    void start_batch(double share, bool unweight);
    IntegralEstimate add_step_ratios(
        const IntegralEstimate& first, const std::vector<StepSums>& step_sums
    ) const;
    // the step sums since the last reset of the event files
    std::vector<StepSums> current_step_sums() const;
    void apply_truncation_budget();
    void apply_step_truncation_budget(std::size_t step, std::size_t count_target);
    void update_status_integrals();
    void unweight_step_file(MixMaxRandom& rand_gen);
    StepChainResult step_chain(EventBuffer& weight_buffer, std::size_t index) const;
    ChannelEventGenerator(
        const std::vector<ContextPtr>& contexts,
        std::size_t particle_count,
        const Function& integrand_channel_function,
        const Function& integrand_common_function,
        const Function& integrand_concat_function,
        const Function& unweighter_function,
        const std::optional<Function>& histogram_function,
        const std::string& event_file,
        const std::string& weight_file,
        std::size_t subprocess_index,
        const std::string& name,
        const GeneratorConfig& config,
        const std::vector<Histogram>& histograms
    );
    void init_used_globals();
    void init_runtimes();
    void init_field_indices();

    struct ContextRuntimes {
        RuntimePtr integrand_channel = nullptr;
        RuntimePtr integrand_common = nullptr;
        RuntimePtr integrand_concat = nullptr;
        RuntimePtr unweighter = nullptr;
        RuntimePtr vegas_histogram = nullptr;
        RuntimePtr discrete_histogram = nullptr;
        RuntimePtr observable_histograms = nullptr;
        RuntimePtr step_random = nullptr;
    };

    struct FieldIndices {
        int weight, momenta;
        int color_index, helicity_index, diagram_index, flavor_index;
        int ren_scale, alpha_qcd;
        int x1, fact_scale1, x2, fact_scale2, partial_weight_product;
        int cluster_scales;
        int alphas_scales;
        // x, pdg, q, info, lead_q of the pdf ladder
        std::array<int, 5> ladder;
        int subprocess_index;
        int bias;
        int matrix_element;
        int random, rest;
    };

    GeneratorStatus _status;
    GeneratorConfig _config;
    std::vector<ContextPtr> _contexts;
    std::vector<ContextRuntimes> _runtimes;
    int _event_layout_extra_flags;
    int _particle_layout_extra_flags;
    DataLayout _event_file_layout;
    std::optional<EventFile> _event_file;
    std::optional<EventFile> _weight_file;
    std::string _weight_file_path;
    std::optional<VegasGridOptimizer> _vegas_optimizer;
    std::optional<DiscreteOptimizer> _discrete_optimizer;
    std::size_t _batch_size;
    std::size_t _particle_count;
    Function _integrand_channel_function;
    Function _integrand_common_function;
    Function _integrand_concat_function;
    Function _unweighter_function;
    std::optional<Function> _histogram_function;
    RunningIntegral _cross_section;
    RunningIntegral _abs_cross_section;
    PlannedIntegral _integral;
    double _max_weight = 0.;
    bool _max_weight_fixed = false;
    // mean and standard error
    std::optional<std::pair<double, double>> _abs_integral_prior;
    std::size_t _abs_integral_prior_count = 0;
    // see set_expected()
    double _expected_abs_integral = 0.;
    double _expected_efficiency = 0.;
    // for the target count, see plan_vegas_batch()
    double _planned_count = std::numeric_limits<double>::infinity();
    std::optional<std::pair<double, double>> _integral_prior;
    std::size_t _count_requested_opt = 0;
    // Monotonic per-job counters keying each job's deterministic random stream;
    // never reset. Separate for survey/generate so neither depends on the other.
    std::size_t _survey_rng_seq = 0;
    std::size_t _generate_rng_seq = 0;
    // Progress of unweight_file(): the number of weights scanned and accepted under
    // the current _max_weight. Reset to 0 whenever _max_weight changes.
    std::size_t _unweighted_count = 0;
    std::size_t _unweighted_accept_count = 0;
    std::size_t _iters_without_improvement = 0;
    double _best_rsd = std::numeric_limits<double>::max();
    std::vector<double> _large_weights;
    // with the same weights as _integral
    PlannedHistograms _histograms;
    std::unordered_set<std::string> _used_globals;
    FieldIndices _field_indices;
    NamedVector<Type> _event_types;
    std::array<bool, 3> _provided_indices{true, true, true};
    std::vector<StepSettings> _step_settings;
    std::vector<StepState> _step_states;
    std::vector<double> _loaded_step_max_weights;
    double _first_step_count = 0.;
    // expected number of unweighted events, counted in the commit order of the
    // jobs to freeze the maximum weight independently of the thread timing
    double _freeze_count = 0.;
    StepIntegral _completed;
    PlannedStepSums _planned_step_sums;
    std::size_t _event_epoch = 0;
    std::optional<std::size_t> _first_pass_freeze_max_weight_after;

    friend void to_json(nlohmann::json& j, const ChannelEventGenerator& channel);
};

void to_json(nlohmann::json& j, const ChannelEventGenerator& channel);

} // namespace madspace
