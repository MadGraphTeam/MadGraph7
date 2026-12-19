#include "madspace/driver/event_histograms.hpp"

#include <algorithm>
#include <cmath>
#include <map>

using namespace madspace;
using json = nlohmann::json;

namespace {

bool layout_has(const DataLayout& layout, const std::string& name) {
    for (auto& field : layout.event_layout()) {
        if (field.name == name) {
            return true;
        }
    }
    return false;
}

} // namespace

EventHistograms::EventHistograms(
    ContextPtr context,
    const std::vector<EventHistogramSpec>& specs,
    const std::vector<std::optional<SubprocessObservables>>& observables,
    double reference_weight
) :
    _context(context),
    _specs(specs),
    _reference_weight(
        std::isfinite(reference_weight) && reference_weight != 0.
            ? reference_weight
            : 1.
    ) {
    if (!context) {
        throw std::invalid_argument("EventHistograms requires a context");
    }
    std::size_t observable_count = 0;
    _row_offsets.push_back(0);
    for (auto& spec : _specs) {
        if (spec.bin_count == 0 || !(spec.max > spec.min)) {
            throw std::invalid_argument(
                std::format("invalid binning for histogram '{}'", spec.name)
            );
        }
        // a from_weight histogram is filled from the event record, so it does
        // not consume one of the subprocess's observables
        if (spec.from_weight) {
            _observable_index.push_back(std::nullopt);
        } else {
            _observable_index.push_back(observable_count);
            ++observable_count;
        }
        _row_offsets.push_back(_row_offsets.back() + spec.bin_count + 2);
    }
    for (auto& obs : observables) {
        if (!obs) {
            _functions.push_back(std::nullopt);
            continue;
        }
        if (obs->values.observables().size() != observable_count) {
            throw std::invalid_argument(
                "EventHistograms: one observable per histogram expected"
            );
        }
        _functions.push_back(
            ObservableFunction{
                .function = obs->values.function(),
                .particle_count = obs->particle_count,
            }
        );
    }
}

// Leases a free slot (or a new one) to one fill, returned when it ends.
class EventHistograms::SlotLease {
public:
    explicit SlotLease(EventHistograms& hists) : _hists(hists) {
        std::lock_guard<std::mutex> lock(hists._mutex);
        if (hists._free_slots.empty()) {
            hists._slots.push_back(std::make_unique<Slot>());
            _slot = hists._slots.back().get();
            _slot->runtimes.resize(hists._functions.size());
        } else {
            _slot = hists._free_slots.back();
            hists._free_slots.pop_back();
        }
    }
    ~SlotLease() {
        std::lock_guard<std::mutex> lock(_hists._mutex);
        _hists._free_slots.push_back(_slot);
    }
    SlotLease(const SlotLease&) = delete;
    SlotLease& operator=(const SlotLease&) = delete;
    Slot& operator*() const { return *_slot; }

private:
    EventHistograms& _hists;
    Slot* _slot;
};

std::size_t EventHistograms::weight_count() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _total.weight_count;
}

void EventHistograms::fill(
    EventBuffer& buffer,
    const std::vector<double>& syst_weights,
    std::size_t weight_count
) {
    BatchSums batch;
    fill(buffer, syst_weights, weight_count, batch);
    add(batch);
}

void EventHistograms::fill(
    EventBuffer& buffer,
    const std::vector<double>& syst_weights,
    std::size_t weight_count,
    BatchSums& batch
) {
    std::size_t count = buffer.event_count();
    if (count == 0) {
        return;
    }
    if (syst_weights.size() < count * weight_count) {
        throw std::invalid_argument("EventHistograms: too few systematic weights");
    }
    std::size_t columns = weight_count + 1;
    if (batch.sums.empty()) {
        batch.weight_count = weight_count;
        batch.sums.assign(_row_offsets.back() * columns, 0.);
        batch.square_sums.assign(batch.sums.size(), 0.);
    } else if (weight_count != batch.weight_count) {
        throw std::invalid_argument("EventHistograms: inconsistent weight count");
    }
    bool has_subproc = layout_has(buffer.layout(), "subprocess_index");

    // group the events by subprocess (the observables depend on the particle
    // content), evaluate the observables per group
    std::map<int, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < count; ++i) {
        int subproc = has_subproc ? buffer.event(i).subprocess_index().value() : 0;
        if (subproc >= 0 && static_cast<std::size_t>(subproc) < _functions.size() &&
            _functions.at(subproc)) {
            groups[subproc].push_back(i);
        }
    }
    // values[spec][event index in buffer], NaN when not evaluated
    std::vector<std::vector<double>> values(
        _specs.size(), std::vector<double>(count, std::nan(""))
    );
    std::vector<TensorVec> group_outputs;
    SlotLease lease(*this);
    auto& runtimes = (*lease).runtimes;
    for (auto& [subproc, indices] : groups) {
        auto& function = _functions.at(subproc).value();
        std::size_t pc = function.particle_count;
        Tensor momenta(DataType::dt_float64, {indices.size(), pc, 4});
        auto view = momenta.view<double, 3>();
        for (std::size_t n = 0; n < indices.size(); ++n) {
            for (std::size_t j = 0; j < pc; ++j) {
                auto particle = buffer.particle(indices[n], j);
                view[n][j][0] = particle.energy();
                view[n][j][1] = particle.px();
                view[n][j][2] = particle.py();
                view[n][j][3] = particle.pz();
            }
        }
        auto& runtime = runtimes.at(subproc);
        if (!runtime) {
            std::lock_guard<std::mutex> lock(_build_mutex);
            runtime = build_runtime(function.function, _context, false);
        }
        TensorVec outputs = runtime->run({momenta});
        for (std::size_t o = 0; o < _specs.size(); ++o) {
            if (!_observable_index.at(o)) {
                continue; // filled from the event weight below
            }
            Tensor out = outputs.at(_observable_index.at(o).value()).cpu().contiguous();
            if (out.shape().size() == 1) {
                auto out_view = out.view<double, 1>();
                for (std::size_t n = 0; n < indices.size(); ++n) {
                    values[o][indices[n]] = out_view[n];
                }
            } else {
                // vector-valued observable: histogram its first component, as
                // op_histogram does
                auto out_view = out.view<double, 2>();
                for (std::size_t n = 0; n < indices.size(); ++n) {
                    values[o][indices[n]] = out_view[n][0];
                }
            }
        }
    }

    for (std::size_t i = 0; i < count; ++i) {
        double w0 = buffer.event(i).weight();
        for (std::size_t o = 0; o < _specs.size(); ++o) {
            auto& spec = _specs[o];
            double value = spec.from_weight ? w0 / _reference_weight : values[o][i];
            if (std::isnan(value)) {
                continue;
            }
            double frac = (value - spec.min) / (spec.max - spec.min);
            std::size_t bin;
            if (frac < 0.) {
                bin = 0;
            } else if (frac >= 1.) {
                bin = spec.bin_count + 1;
            } else {
                bin = static_cast<std::size_t>(std::floor(frac * spec.bin_count)) + 1;
            }
            double* sums = &batch.sums[(_row_offsets[o] + bin) * columns];
            double* squares = &batch.square_sums[(_row_offsets[o] + bin) * columns];
            sums[0] += w0;
            squares[0] += w0 * w0;
            const double* weights = syst_weights.data() + i * weight_count;
            for (std::size_t k = 0; k < weight_count; ++k) {
                sums[k + 1] += weights[k];
                squares[k + 1] += weights[k] * weights[k];
            }
        }
    }
    batch.event_count += count;
}

void EventHistograms::add(BatchSums& batch) {
    if (batch.event_count == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(_mutex);
    if (_total.event_count == 0) {
        _total.weight_count = batch.weight_count;
        _total.sums.assign(batch.sums.size(), 0.);
        _total.square_sums.assign(batch.sums.size(), 0.);
    } else if (batch.weight_count != _total.weight_count) {
        throw std::invalid_argument("EventHistograms: inconsistent weight count");
    }
    for (std::size_t i = 0; i < batch.sums.size(); ++i) {
        _total.sums[i] += batch.sums[i];
        _total.square_sums[i] += batch.square_sums[i];
    }
    _total.event_count += batch.event_count;
    std::fill(batch.sums.begin(), batch.sums.end(), 0.);
    std::fill(batch.square_sums.begin(), batch.square_sums.end(), 0.);
    batch.event_count = 0;
}

json EventHistograms::to_json(const SystematicsCalculator* systematics) const {
    BatchSums total;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        total = _total;
    }
    std::size_t weight_count = total.weight_count;
    std::size_t event_count = total.event_count;
    json result = json::array();
    if (event_count == 0) {
        for (auto& spec : _specs) {
            result.push_back({
                {"name", spec.name},
                {"min", spec.min},
                {"max", spec.max},
                {"bin_count", spec.bin_count},
            });
        }
        return result;
    }
    double n = static_cast<double>(event_count);
    auto normalised =
        [&](const std::vector<double>& sums,
            const std::vector<double>& squares,
            std::vector<double>& values,
            std::vector<double>& errors) {
            values.resize(sums.size());
            errors.resize(sums.size());
            for (std::size_t b = 0; b < sums.size(); ++b) {
                // the event weights are "average" normalised: the cross section in a
                // bin is the mean of (weight x indicator), its error the standard
                // error of that mean
                values[b] = sums[b] / n;
                double var = (squares[b] - sums[b] * sums[b] / n) / n;
                errors[b] = var > 0. ? std::sqrt(var / n) : 0.;
            }
        };
    std::vector<int> ids;
    std::vector<std::size_t> scale_indices;
    std::vector<PdfGroupInfo> pdf_groups;
    if (systematics && systematics->weight_count() == weight_count) {
        ids = systematics->weight_ids();
        scale_indices = systematics->scale_variation_indices();
        pdf_groups = systematics->pdf_groups();
    }
    for (std::size_t o = 0; o < _specs.size(); ++o) {
        auto& spec = _specs[o];
        std::vector<std::vector<double>> values(weight_count + 1),
            errors(weight_count + 1);
        std::size_t nbins = spec.bin_count + 2;
        std::vector<double> sums(nbins), squares(nbins);
        for (std::size_t c = 0; c <= weight_count; ++c) {
            for (std::size_t b = 0; b < nbins; ++b) {
                std::size_t index = (_row_offsets[o] + b) * (weight_count + 1) + c;
                sums[b] = total.sums[index];
                squares[b] = total.square_sums[index];
            }
            normalised(sums, squares, values[c], errors[c]);
        }
        json weights = json::array();
        for (std::size_t k = 0; k < weight_count; ++k) {
            json entry{{"bin_values", values[k + 1]}, {"bin_errors", errors[k + 1]}};
            if (!ids.empty()) {
                entry["id"] = ids.at(k);
            }
            weights.push_back(entry);
        }
        json hist{
            {"name", spec.name},
            {"min", spec.min},
            {"max", spec.max},
            {"bin_count", spec.bin_count},
            {"bin_values", values[0]},
            {"bin_errors", errors[0]},
            {"weights", weights},
        };
        if (!scale_indices.empty()) {
            std::vector<double> low = values[0], high = values[0];
            for (std::size_t k : scale_indices) {
                for (std::size_t b = 0; b < nbins; ++b) {
                    low[b] = std::min(low[b], values[k + 1][b]);
                    high[b] = std::max(high[b], values[k + 1][b]);
                }
            }
            hist["scale_envelope"] = {{"low", low}, {"high", high}};
        }
        if (!pdf_groups.empty()) {
            json pdf = json::array();
            for (auto& group : pdf_groups) {
                std::vector<double> central(nbins), up(nbins), down(nbins);
                bool any = false;
                for (std::size_t b = 0; b < nbins; ++b) {
                    std::vector<std::pair<int, double>> member_values;
                    for (auto [member, k] : group.members) {
                        member_values.push_back({member, values[k + 1][b]});
                    }
                    std::optional<double> nominal;
                    if (systematics &&
                        group.set_lhaid == systematics->config().nominal_lhaid) {
                        nominal = values[0][b];
                    }
                    auto [c, u, d] = SystematicsCalculator::pdf_uncertainty(
                        group.error_type, nominal, member_values
                    );
                    central[b] = std::isnan(c) ? 0. : c;
                    up[b] = std::isnan(u) ? 0. : u;
                    down[b] = std::isnan(d) ? 0. : d;
                    any |= !std::isnan(u);
                }
                if (any) {
                    pdf.push_back({
                        {"pdf_set", group.set_name},
                        {"pdf_lhaid", group.set_lhaid},
                        {"error_type", group.error_type},
                        {"central", central},
                        {"uncertainty_up", up},
                        {"uncertainty_down", down},
                    });
                }
            }
            hist["pdf_uncertainty"] = pdf;
        }
        result.push_back(hist);
    }
    return result;
}
