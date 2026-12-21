#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "madspace/compgraphs.hpp"
#include "madspace/driver/backend.hpp"
#include "madspace/driver/channel_generator.hpp"
#include "madspace/driver/discrete_optimizer.hpp"
#include "madspace/driver/event_histograms.hpp"
#include "madspace/driver/format.hpp"
#include "madspace/driver/generator_data.hpp"
#include "madspace/driver/io.hpp"
#include "madspace/driver/lhe_output.hpp"
#include "madspace/driver/status_file.hpp"
#include "madspace/driver/systematics.hpp"
#include "madspace/driver/vegas_optimizer.hpp"
#include "madspace/driver/weighting_pipeline.hpp"
#include "madspace/phasespace.hpp"

namespace madspace {

/**
 * The iterations of @ref EventGenerator::integrate, those of a fixed-order run
 * of the mint integrator of MadFKS.
 */
struct IntegrationConfig {
    /// Points per channel of the first grid iteration.
    std::size_t grid_points = 2000;
    /// Number of grid iterations, which only adapt the integrands. Their
    /// results are discarded.
    std::size_t grid_iterations = 4;
    /// Points per channel of the first iteration kept for the result, and the
    /// least per channel of every later one.
    std::size_t points = 4000;
    /// Largest number of iterations kept for the result.
    std::size_t max_iterations = 50;
    /// The relative accuracy of the sum of the channels at which the
    /// iterations stop. Towards it the grid iterations double their points
    /// and the points of the next iteration are those the error implies are
    /// missing. Zero or negative runs fixed points: every grid iteration
    /// @ref grid_points and all @ref max_iterations kept iterations
    /// @ref points per channel.
    double accuracy = 0.;
};

/**
 * Drives event generation across every channel of a subprocess.
 *
 * Coordinates a group of @ref ChannelEventGenerator instances that share the
 * same list of @ref Context devices: runs their survey, dispatches and
 * collects generation batches so multiple channels and devices stay busy
 * concurrently, and combines the resulting per-channel weighted events into
 * unweighted output (@ref combine_to_compact_npy, @ref combine_to_lhe_npy,
 * @ref combine_to_lhe).
 */
class EventGenerator {
public:
    /// Default-constructed @ref GeneratorConfig.
    static const GeneratorConfig default_config;
    /// Install `func`, called periodically during @ref generate to check for
    /// a requested abort.
    static void set_abort_check_function(std::function<void(void)> func) {
        _abort_check_function = func;
    }
    /// Ask a running @ref generate to stop early (or withdraw the request with
    /// `stop = false`). The batches in flight still finish, then the events
    /// generated so far are kept: the target count is lowered until every
    /// channel has its share of it, see @ref generate. Safe to call from a
    /// signal handler.
    static void request_stop(bool stop = true) { _stop_requested = stop; }
    /// Whether @ref request_stop asked the generation to stop.
    static bool stop_requested() { return _stop_requested; }
    /// Change the number of events @ref generate aims for. The batches not
    /// dispatched yet are dropped; it takes effect once the batches in flight
    /// are committed, as do the shares of the channels.
    void set_target_count(std::size_t target_count) {
        _pending_target_count = target_count;
    }
    /// Change the thread count of the CPU contexts. The dispatch of new batches
    /// pauses until the ones in flight are committed, as the per-thread resources
    /// cannot grow while jobs use them; the events do not change.
    void set_thread_count(std::size_t thread_count) {
        _pending_thread_count = thread_count;
    }
    /// Thread count of the first CPU context, 0 without one.
    std::size_t cpu_thread_count() const;
    /**
     * Estimate the events that @ref request_stop would keep now, without
     * changing anything: the channel with the fewest events for its share of
     * the integral limits the total (see @ref generate).
     *
     * @return The event count, the name of the limiting channel and its share
     *         of the integral.
     */
    std::tuple<std::size_t, std::string, double> stop_estimate() const;
    /// Print the progress boxes again (pretty verbosity only), after something
    /// else was written to the terminal during @ref generate.
    void redraw_progress() const;

    /**
     * @param contexts    One context per device to run on, shared by every
     *                    channel.
     * @param channels    The channels to generate, e.g. one per @ref
     *                    Topology channel of the subprocess.
     * @param seed        Top-level run seed every channel's RNG streams are
     *                    derived from.
     * @param status_file Optional status file progress is periodically
     *                    written to.
     * @param config      Generator configuration.
     * @param groups      Groups of channels with re- and unweighting steps
     *                    after their first unweighting, see @ref WeightingStep.
     *                    The integrals and event counts are then those after
     *                    the last step.
     */
    EventGenerator(
        const std::vector<ContextPtr>& contexts,
        const std::vector<std::shared_ptr<ChannelEventGenerator>>& channels,
        std::uint64_t seed,
        std::shared_ptr<StatusFile> status_file = nullptr,
        const GeneratorConfig& config = default_config,
        const std::vector<WeightingGroup>& groups = {}
    );
    EventGenerator(EventGenerator&&) = delete;
    EventGenerator& operator=(EventGenerator&&) = delete;
    EventGenerator(const EventGenerator&) = delete;
    EventGenerator& operator=(const EventGenerator&) = delete;
    /// Run the survey/optimization phase of every channel. @p survey_pass
    /// salts job seeds so repeated calls on the same channels (e.g.
    /// re-surveying after simplification) don't share a seed stream.
    void survey(std::size_t survey_pass = 0);
    /// Generate unweighted events until every channel reaches its target
    /// count. After @ref request_stop, it stops dispatching batches and lowers
    /// the target to what every channel can deliver for its share of the
    /// integral; the extra events of the other channels are dropped.
    void generate();
    /**
     * Integrate channels of fixed-order integrands (see
     * @ref GeneratorIntegrand::unweighted), as the mint integrator of MadFKS
     * does: grid iterations that adapt the VEGAS grids and the
     * @ref IterationState of each channel, whose results are discarded, then
     * iterations kept for the result, which adapt as well, until the
     * accuracy of @p config is reached. The points of a kept iteration go to
     * the channels by the standard deviations of their weights, at least a
     * tenth of an even share each. The results are those of each channel,
     * @ref ChannelEventGenerator::cross_section and its
     * @ref ChannelEventGenerator::iteration_state.
     *
     * @throws std::invalid_argument if a channel has unweighted events.
     */
    void integrate(const IntegrationConfig& config = {});
    /// Run only the VEGAS and channel-weight optimization of every channel
    /// that still needs it, until all are optimized. No events are kept.
    void optimize();
    /// Like @ref generate, but every channel with a nonzero cross section runs
    /// until it has `freeze_max_weight_after` unweighted events (the largest value
    /// of its steps, if higher), regardless of its share of the cross section, so
    /// that its maximum weight is final
    /// (see @ref ChannelEventGenerator::max_weight). The events are not meant
    /// to be combined.
    void fix_max_weights();
    /**
     * Combine every channel's generated events into a single unweighted
     * `.npy` file.
     *
     * @param file_name    Output file base name.
     * @param systematics  Optional; adds the scale/PDF variation weights to
     *                     the written events (`.npy` columns `rwgt_<id>`).
     * @param histograms   Optional; filled with the written events and all
     *                     their weights (recorded under `"event_histograms"`
     *                     in the status file).
     */
    void combine_to_compact_npy(
        const std::string& file_name,
        SystematicsCalculator* systematics = nullptr,
        EventHistograms* histograms = nullptr
    );
    /// Like @ref combine_to_compact_npy, additionally completing every event
    /// with `lhe_completer` and writing its LHE-ready particle records to the
    /// `.npy` file.
    void combine_to_lhe_npy(
        const std::string& file_name,
        LHECompleter& lhe_completer,
        SystematicsCalculator* systematics = nullptr,
        EventHistograms* histograms = nullptr
    );
    /// Like @ref combine_to_lhe_npy, writing a complete LHE file with @p meta
    /// as its `<init>` header instead of a `.npy` file. With @p gzip_device the
    /// file is gzip-compressed on that device with @p gzip_algorithm (see
    /// @ref Device::gzip_compressor).
    void combine_to_lhe(
        const std::string& file_name,
        LHECompleter& lhe_completer,
        const LHEMeta& meta = {},
        SystematicsCalculator* systematics = nullptr,
        EventHistograms* histograms = nullptr,
        DevicePtr gzip_device = nullptr,
        int gzip_algorithm = default_gzip_algorithm
    );
    /// Combined progress snapshot over every channel.
    GeneratorStatus status() const { return _status; }
    /// Per-channel progress snapshots.
    std::vector<GeneratorStatus> channel_status() const;
    /// Combined observable histograms over every channel.
    std::vector<Histogram> histograms() const;
    /// Names of the compute-graph globals used by any channel's integrand.
    std::unordered_set<std::string> used_globals() const;
    /// The channels passed to the constructor.
    const std::vector<std::shared_ptr<ChannelEventGenerator>>& channels() const {
        return _channels;
    };

private:
    struct CombineChannelData {
        std::size_t cum_count;
        EventBuffer event_buffer;
        EventBuffer weight_buffer;
        std::size_t buffer_index;
    };
    struct TimingData {
        double wall_time_sec;
        double cpu_time_sec;
    };
    inline static std::function<void(void)> _abort_check_function = [] {};
    inline static std::atomic<bool> _stop_requested = false;
    // set_target_count(), applied between rounds, and set_thread_count(), applied
    // once no job is in flight
    std::optional<std::size_t> _pending_target_count;
    std::optional<std::size_t> _pending_thread_count;

    GeneratorConfig _config;
    std::vector<std::shared_ptr<ChannelEventGenerator>> _channels;
    GeneratorStatus _status;
    std::vector<ContextPtr> _contexts;
    std::unordered_map<std::size_t, GeneratorBatchJob> _running_jobs;
    std::vector<ReadyJob> _ready_jobs;
    std::size_t _job_id;
    std::vector<std::size_t> _channel_job_counts;
    std::vector<bool> _channel_optimizing;
    std::vector<double> _channel_integral_fractions;
    std::vector<std::size_t> _context_job_counts;
    // invalid step values per channel that were already warned about
    std::vector<std::size_t> _warned_invalid_step_values;
    // True while a channel has a steady-state batch dispatched but not yet fully
    // committed; keeps next_batch_event_count() from double-counting in-flight work.
    std::vector<bool> _channel_batch_pending;
    // True once all events of a channel's current generation ReadyJob are dispatched.
    // finish_channel_job() needs this besides channel_job_count == 0, since the count
    // can hit zero between one sub-job's commit and the next one's dispatch.
    std::vector<bool> _channel_batch_dispatch_done;
    // Round-robin position into _ready_jobs, kept across start_jobs() calls so that
    // channels' batches interleave.
    std::size_t _ready_job_rr_cursor = 0;
    // Per-channel commit ordering. _channel_gen_order holds a channel's dispatched job
    // ids in dispatch order and _channel_ready_gen the completed ones; the front of the
    // deque is the next commit due. A deque is needed since a channel's ids are not
    // contiguous.
    std::vector<std::deque<std::size_t>> _channel_gen_order;
    std::vector<std::set<std::size_t>> _channel_ready_gen;
    // Same for the unweight stage; the order is appended when the generate stage
    // commits, which is when the unweight stage is queued.
    std::vector<std::deque<std::size_t>> _channel_unweight_order;
    std::vector<std::set<std::size_t>> _channel_unweight_ready;
    // Per-context queue of job ids awaiting unweight-stage dispatch, drained with
    // priority by start_jobs().
    std::vector<std::vector<std::size_t>> _context_unweight_queue;
    ResultQueue _result_queue;
    std::unique_ptr<WeightingPipeline> _pipeline;

    // Base seed for reproducible event generation.
    std::uint64_t _seed;

    // unweight_all() may run more than once per generate(); this counter salts its
    // seeds so repeated calls don't replay the same stream.
    std::size_t _unweight_call_index = 0;

    // What a run of the generate loop does; see run_generate().
    enum class GenerateMode { events, optimize_only, fix_max_weights };
    void run_generate(GenerateMode mode);
    // survey and generate need channels with unweighted events
    void check_unweighted_channels() const;
    // Channels with an optimizer, and how many of them are optimized.
    std::pair<std::size_t, std::size_t> optimized_channel_count() const;
    GenerateMode _generate_mode = GenerateMode::events;

    // Scheduling context for the running survey()/generate() call, read by
    // start_jobs() to derive job seeds.
    bool _survey_job = false;
    std::size_t _survey_pass = 0;

    // survey() only: generate completions are committed in ascending job id, with
    // _commit_cursor as the next id due.
    std::set<std::size_t> _ready_gen;
    std::size_t _commit_cursor = 0;

    std::chrono::time_point<std::chrono::steady_clock> _start_time;
    std::size_t _start_cpu_microsec;
    std::chrono::time_point<std::chrono::steady_clock> _last_print_time;
    PrettyBox _pretty_box_upper;
    PrettyBox _pretty_box_lower;
    std::shared_ptr<StatusFile> _status_file;
    std::unordered_map<std::string, TimingData> _timing_data;
    SystematicsCalculator* _systematics = nullptr;
    EventHistograms* _event_histograms = nullptr;

    void commit_generate_job(GeneratorBatchJob& job);
    void commit_unweight_job(GeneratorBatchJob& job);
    void finish_channel_job(const GeneratorBatchJob& job);
    std::size_t next_batch_event_count(std::size_t channel_index) const;
    std::size_t start_jobs();
    std::size_t wait_for_result(std::size_t& in_flight);
    void reset_jobs();
    // Drop the batches not dispatched yet, so that the round ends early.
    void drop_ready_jobs();
    void update_integral();
    void update_integral_status();
    // With `final_step`, the integrals after the weighting steps are used. They
    // only change in a fixed order once the steps are drained.
    // Without `target_count`, the configured one is shared between the channels.
    // `tighten_max_weights` is passed to ChannelEventGenerator::set_target_count.
    void update_integral_fractions(
        bool final_step = true,
        std::optional<std::size_t> target_count = {},
        bool tighten_max_weights = true
    );
    // After request_stop(): lower the target until every channel has its share.
    void finish_stopped_generation();
    // Apply set_target_count() and set_thread_count(), with no job in flight.
    void apply_pending_changes();
    void apply_thread_count();
    void update_counts();
    void reset_start_time();
    void add_timing_data(const std::string& key);
    void unweight_all();
    std::tuple<std::vector<CombineChannelData>, std::size_t, std::vector<double>>
    init_combine();
    void read_and_combine(
        std::vector<CombineChannelData>& channel_data,
        EventBuffer& buffer,
        const std::vector<double>& norm_factors,
        MixMaxRandom& rand_gen
    );
    // run the re- and unweighting steps of all collected events
    void drain_pipeline();
    // Statistics of the passes: the first unweighting, then the steps. A step
    // that does not unweight has no efficiency (NaN). The efficiencies and
    // RSDs only use events that have gone through the pass, whatever is still
    // in later passes.
    struct PassStatistics {
        bool unweight;
        double efficiency;
        // relative standard deviation of the weight leaving the pass, since the
        // last unweighting
        double rsd;
    };
    struct PassSummary {
        double first_efficiency_after_cuts;
        std::vector<PassStatistics> passes;
    };
    PassSummary pass_statistics() const;
    // Overall unweighting efficiency of the events that have gone through all
    // passes, NaN if there are none.
    double unweighting_efficiency(bool after_cuts) const;
    // formats the pass efficiencies and RSDs, "-" for NaN
    std::pair<std::string, std::string> pass_strings() const;
    // start the jobs of the steps whose batches are full, and the partial ones
    // once the generation jobs leave threads idle
    std::size_t start_pipeline_jobs();
    // Layout of the combined events as read from the channel files
    DataLayout combined_layout() const;
    // Layout of the written events: the reweighting inputs are dropped unless
    // requested, and the systematic weight columns are appended
    DataLayout output_layout(int event_flags, std::size_t particle_flags) const;
    void copy_event_fields(
        EventBuffer& in_buffer,
        std::size_t in_index,
        EventBuffer& out_buffer,
        std::size_t out_index,
        const std::vector<double>& syst_weights
    );
    void fill_systematics(
        LHEEvent& lhe_event,
        EventBuffer& buffer,
        std::size_t event_index,
        const std::vector<double>& syst_weights,
        const std::vector<int>& syst_ids
    );
    // systematics weights + event histograms for one combined batch
    void process_combined_batch(
        EventBuffer& buffer,
        std::vector<double>& syst_weights,
        EventHistograms::BatchSums& histogram_sums
    );

    void init_status(const std::string& status);
    void write_status(const std::string& status, bool force_write);

    void print_survey_init();
    void print_survey_update(
        bool done,
        std::size_t done_event_count,
        std::size_t total_event_count,
        std::size_t iter
    );
    void print_survey_update_pretty(
        bool done,
        std::size_t done_event_count,
        std::size_t total_event_count,
        std::size_t iter
    );
    void print_survey_update_log(
        bool done,
        std::size_t done_event_count,
        std::size_t total_event_count,
        std::size_t iter
    );

    void warn_invalid_step_values();
    void print_gen_init();
    void print_gen_update(bool done);
    void print_gen_update_pretty(bool done);
    void print_gen_update_log(bool done);

    void print_combine_init();
    void print_combine_update(std::size_t count);
    void print_combine_update_pretty(std::size_t count);
    void print_combine_update_log(std::size_t count);

    friend void
    to_json(nlohmann::json& j, const EventGenerator::TimingData& timing_data);
};

void to_json(nlohmann::json& j, const EventGenerator::TimingData& timing_data);

} // namespace madspace
