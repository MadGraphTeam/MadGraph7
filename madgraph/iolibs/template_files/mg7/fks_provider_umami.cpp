// The matrix elements of the Fortran provider (fks_provider.f) as UMAMI libraries,
// with the provisional NLO keys of umami.h, until MadMatrix or pyAmpliCol give them:
// one matrix element per library (fks_provider_library.cpp), see
// madgraph/mg7/nlo/libraries.py for their names and conventions.
//
// The Fortran runs in worker processes, as the MadLoop of the loop-induced processes
// (worker_process.hpp). The matrix elements of a P* directory share a pool of them, a
// call takes one for as long as it runs. So calls of different threads run in
// parallel and never wait for each other, and a directory has at most one process per
// thread. Every worker sees the same points first, so the values do not depend on
// the worker that a point goes to.
#include "fks_provider_umami.h"
#include "fks_provider_worker.h"
#include "worker_process.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace {

constexpr const char* title = "fks_provider";
// the strong coupling of the blocks, g_s = 1
constexpr double unit_alpha_s = 1. / (4. * M_PI);
// the Born and the reals of MadFKS learn their helicity filters on 20 calls, and
// COLLIER its cache on the first ones
constexpr int tree_warm_up_calls = 24, virtual_warm_up_calls = 4;
// the relative accuracy beyond which MadFKS sets the finite part of an order to zero
// (BinothLHA.f)
constexpr double worst_accuracy = 0.05;

using Momentum = std::array<double, 4>;

// the numbers of a file fks_provider_libraries*.dat by name, see
// ProviderLibraries
class Tables {
public:
    explicit Tables(const std::string& content) {
        std::istringstream lines(content);
        for (std::string line; std::getline(lines, line);) {
            std::istringstream row(line);
            std::string name;
            row >> name;
            auto& values = _values[name];
            for (double value; row >> value;) {
                values.push_back(value);
            }
        }
    }
    bool has(const std::string& name) const { return _values.count(name) > 0; }
    const std::vector<double>& numbers(const std::string& name) const {
        auto found = _values.find(name);
        if (found == _values.end()) {
            throw std::runtime_error("the tables of fks_provider have no " + name);
        }
        return found->second;
    }
    std::vector<int> integers(const std::string& name) const {
        const auto& values = numbers(name);
        return {values.begin(), values.end()};
    }
    int integer(const std::string& name) const { return integers(name).at(0); }

private:
    std::map<std::string, std::vector<double>> _values;
};

// The calls of the blocks of a subprocess since the library was loaded, for
// fks_provider_statistics
struct Statistics {
    enum Name { real, born, links, loop, ew_sudakov, name_count };
    enum Entry { requests, points, evaluations, seconds, entry_count };
    std::mutex mutex;
    double calls[name_count][entry_count] = {};
    double loop_status[4] = {};
};

Statistics& statistics(const std::string& tables) {
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<Statistics>> all;
    std::lock_guard<std::mutex> lock(mutex);
    auto& entry = all[tables];
    if (!entry) {
        entry = std::make_unique<Statistics>();
    }
    return *entry;
}

// ---- kinematics, with the operations of partonic_frame and momenta_at_rest of
// provider.py, so that both evaluate at the same momenta: near a singular limit the
// matrix elements amplify their rounding

double square(const Momentum& p) {
    return p[0] * p[0] - (p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
}

// a boost along z, the cosh and sinh of its rapidity
struct Boost {
    double ch = 1, sh = 0;

    void apply(double* p) const {
        const double e = p[0], z = p[3];
        p[0] = ch * e + sh * z;
        p[3] = sh * e + ch * z;
    }
};

// boosts n momenta to their partonic centre-of-mass frame, not those of a decay
Boost to_partonic_frame(double* p, int n, int incoming) {
    Boost boost;
    if (incoming == 1) {
        return boost;
    }
    const double e = p[0] + p[4], z = p[3] + p[7];
    const double mass = std::sqrt((e - z) * (e + z));
    if (mass > 0) {
        boost = {e / mass, -z / mass};
    }
    for (int i = 0; i < n; ++i) {
        boost.apply(p + 4 * i);
    }
    if (n == 3) {
        // one final-state particle, at rest: the helicity vectors of MadGraph follow
        // the direction of its three-momentum, which rounding would choose
        Momentum legs[2], total;
        for (int mu = 0; mu < 4; ++mu) {
            legs[0][mu] = p[mu];
            legs[1][mu] = p[4 + mu];
            total[mu] = p[mu] + p[4 + mu];
        }
        const double s = std::max(square(total), 0.), rs = std::sqrt(s);
        const double m1 = std::max(square(legs[0]), 0.),
                     m2 = std::max(square(legs[1]), 0.);
        const double safe = rs > 0 ? rs : 1.;
        const double e1 = (s + m1 - m2) / (2 * safe), e2 = (s - m1 + m2) / (2 * safe);
        const double k = std::sqrt(std::max(e1 * e1 - m1, 0.));
        const double rest[12] = {e1, 0, 0, k, e2, 0, 0, -k, rs, 0, 0, 0};
        std::copy_n(rest, 12, p);
    }
    return boost;
}

// The azimuthal phase -exp(2 i psi) of a vector about a massless leg in the helicity
// basis of MadGraph (helicity_phase of provider.py), and the square of its transverse
// part. Zero for a vector along the leg.
struct Polarization {
    std::complex<double> phase;
    double transverse;

    Polarization(const double* leg, const double* vector) {
        const double ratio = vector[0] / leg[0];
        const double length =
            std::sqrt(leg[1] * leg[1] + leg[2] * leg[2] + leg[3] * leg[3]);
        double v[3], n[3], along = 0;
        for (int i = 0; i < 3; ++i) {
            v[i] = vector[i + 1] - ratio * leg[i + 1];
            n[i] = leg[i + 1] / length;
        }
        for (int i = 0; i < 3; ++i) {
            along += v[i] * n[i];
        }
        transverse = 0;
        for (int i = 0; i < 3; ++i) {
            const double part = v[i] - along * n[i];
            transverse += part * part;
        }
        const double cth = n[2], sth = std::sqrt(std::max(1 - cth * cth, 0.));
        const double cph = sth == 0 ? 1. : n[0] / sth, sph = sth == 0 ? 0. : n[1] / sth;
        const double a = v[0] * cth * cph + v[1] * cth * sph - v[2] * sth;
        const double b = -v[0] * sph + v[1] * cph;
        const double norm = std::hypot(a, b);
        const std::complex<double> z(
            norm > 0 ? a / norm : 0., norm > 0 ? b / norm : 0.
        );
        phase = -z * z;
    }
};

// ---- the processes

// a block of the Fortran at an FKS configuration
struct Request {
    int block = 0, configuration = 0;
    // legs of the real process, two per linked Born
    std::vector<int> pairs = {};
};

// What the workers of a subprocess at one param_card have in common: of a
// directory, or with merged flavors of one of its flavor classes
struct Process {
    std::string directory, tables_path, card;
    Tables tables;
    // an FKS configuration of the subprocess, for the blocks that depend on none
    int first_configuration;
    int real_legs, incoming, positions, split_orders, channels, flows;

    Process(
        const std::string& directory,
        const std::string& tables_path,
        const std::string& tables,
        const std::string& card
    ) :
        directory(directory),
        tables_path(tables_path),
        card(card),
        tables(tables),
        first_configuration(this->tables.integer("first_configuration")),
        real_legs(this->tables.integer("particles")),
        incoming(this->tables.integer("incoming")),
        positions(this->tables.integer("positions")),
        split_orders(this->tables.integer("split_orders")),
        channels(this->tables.integer("channels")),
        flows(this->tables.integer("color_flows")) {
        if (4 * real_legs + 2 > FKS_WORKER_MAX_INPUTS) {
            throw std::runtime_error("too many legs");
        }
    }

    int legs(int block) const {
        return block == FKS_REAL || block == FKS_SCALE ? real_legs : real_legs - 1;
    }
    int inputs(int block) const {
        return 4 * legs(block) + (block == FKS_VIRTUAL ? 2 : 0);
    }

    // the outputs of FKS_BORN: the Born per position, the parts of the counterterms
    // (parts), amp2 of the channels, the weights of the colour flows, the linked Borns
    int part_offset() const { return positions; }
    int amp2_offset() const { return positions * (1 + 4 * split_orders); }
    int flow_offset() const { return amp2_offset() + channels; }
    int link_offset() const { return flow_offset() + flows; }

    int outputs(const Request& request) const {
        switch (request.block) {
        case FKS_REAL:
            return positions;
        case FKS_BORN:
            return link_offset() + positions * (request.pairs.size() / 2);
        case FKS_VIRTUAL:
            return 2 + 4 * positions;
        case FKS_EXTRA:
            return 4 * positions * split_orders;
        case FKS_SCALE:
            return 1;
        case FKS_EW_SUDAKOV:
            return tables.integer("helicity_count") *
                (8 + 2 * tables.integer("interference_count"));
        default: // FKS_MASSES
            return real_legs;
        }
    }

    // amp_split_cnt(position, kind, split order) at `parts`, kind 0 the Born and 1 its
    // azimuthal part
    std::complex<double>
    part(const double* parts, int split_order, int kind, int position) const {
        const double* value =
            parts + 2 * ((2 * split_order + kind) * positions + position);
        return {value[0], value[1]};
    }

    // the points every worker evaluates first, the Born's, then that of the real
    // process of each configuration
    std::mutex mutex;
    std::vector<std::vector<double>> points;
    // whether a worker has gone through the first calls of MadLoop, in which it may
    // write files
    std::atomic<bool> virtual_ready{false};
};

class ProviderWorker : public WorkerProcess {
public:
    explicit ProviderWorker(Process& process) :
        WorkerProcess(
            title,
            process.directory,
            "fks_provider",
            "fks_provider_worker.log",
            FKS_WORKER_PROTOCOL,
            FKS_WORKER_ROWS_OFFSET + rows_size
        ),
        _process(process),
        _header(reinterpret_cast<FksWorkerHeader*>(control())) {
        _header->first_configuration = process.first_configuration;
        std::lock_guard<std::mutex> lock(process.mutex);
        if (process.points.empty()) {
            process.points = fixed_points();
        }
    }

    // the layout of the rows of a request, returns how many fit
    std::size_t begin(const Request& request) {
        const std::size_t inputs = std::max(_process.inputs(request.block), 1);
        const std::size_t outputs = _process.outputs(request);
        if (request.pairs.size() > std::size(_header->pairs)) {
            throw std::runtime_error("too many linked Borns");
        }
        const std::size_t capacity =
            std::min<std::size_t>(rows_size / sizeof(double) / (inputs + outputs), 256);
        if (capacity == 0) {
            throw std::runtime_error("the shared memory is too small");
        }
        _header->block = request.block;
        _header->configuration = request.configuration;
        _header->pair_count = request.pairs.size() / 2;
        std::copy(request.pairs.begin(), request.pairs.end(), _header->pairs);
        _header->control.inputs = inputs;
        _header->control.outputs = outputs;
        _header->control.capacity = capacity;
        if (running() && !warm_up_blocks()) {
            // it had left after being idle, the next request starts another one
            stop();
        }
        return capacity;
    }

    double* input(std::size_t row) {
        return reinterpret_cast<double*>(
                   reinterpret_cast<char*>(_header) + FKS_WORKER_ROWS_OFFSET
               ) +
            row * _header->control.inputs;
    }
    double* output(std::size_t row) {
        return input(_header->control.capacity) + row * _header->control.outputs;
    }

    // evaluate the first rows; the virtual of a point that crashes the worker twice
    // has the return code -1, for the other blocks this is an error
    void evaluate(int count) {
        if (!running()) {
            start();
        }
        _header->batch = 1;
        evaluate_rows(count, [this](int row) {
            if (_header->block != FKS_VIRTUAL) {
                throw std::runtime_error(
                    "the Fortran crashed at a point, see " + directory() +
                    "/fks_provider_worker.log"
                );
            }
            std::fill_n(output(row), _header->control.outputs, 0.);
            output(row)[0] = -1;
        });
    }

private:
    static constexpr std::size_t rows_size = 4 << 20;

    void start() override {
        // read by the worker before its first message
        const TemporaryCard card(_process.card);
        _warm.clear();
        // after a crash one point after the other, to find the one that crashes
        _header->batch = 0;
        launch({"worker", directory(), card.path});
        if (!warm_up_blocks()) {
            stop();
            throw std::runtime_error(
                "the Fortran crashed at its first point, see " + directory() +
                "/fks_provider_worker.log"
            );
        }
    }

    // evaluate the block of the header, and those it needs, at the fixed points if the
    // process has not done so yet, false if the process is gone
    bool warm_up_blocks() {
        const int block = _header->block, configuration = _header->configuration;
        switch (block) {
        case FKS_MASSES:
        case FKS_SCALE:
            return true;
        case FKS_VIRTUAL: {
            // the Born for the couplings of tagged photons
            std::unique_lock<std::mutex> lock(_process.mutex, std::defer_lock);
            if (!_process.virtual_ready) {
                lock.lock();
            }
            const bool done = warm_up_block(FKS_BORN, _process.first_configuration) &&
                warm_up_block(block, 0);
            if (done) {
                _process.virtual_ready = true;
            }
            return done;
        }
        default:
            return warm_up_block(block, configuration);
        }
    }

    bool warm_up_block(int block, int configuration) {
        if (_warm.count({block, configuration})) {
            return true;
        }
        const FksWorkerHeader request = *_header;
        _header->block = block;
        _header->configuration = configuration;
        _header->pair_count = 0;
        _header->control.outputs = _process.outputs({block, configuration});
        const auto& point = _process.points.at(block == FKS_REAL ? configuration : 0);
        std::copy(point.begin(), point.end(), _header->warm_up);
        _header->warm_up_calls =
            block == FKS_VIRTUAL ? virtual_warm_up_calls : tree_warm_up_calls;
        const bool done = this->request(WORKER_WARM_UP);
        *_header = request;
        if (done) {
            _warm.insert({block, configuration});
        }
        return done;
    }

    // a point of each process well above its threshold, with sqrt(s) at the end
    // as the renormalization scale of the virtual and -1 for the sum of its
    // helicities
    std::vector<std::vector<double>> fixed_points() {
        const int configurations = _process.tables.integer("configurations");
        std::mt19937_64 random(20261226);
        std::vector<std::vector<double>> points;
        for (int c = 0; c <= configurations; ++c) {
            const int legs = _process.real_legs - (c == 0), nin = _process.incoming;
            begin({FKS_MASSES, c});
            evaluate(1);
            const double* masses = output(0);
            double in = 0, out = 0;
            for (int i = 0; i < legs; ++i) {
                (i < nin ? in : out) += masses[i];
            }
            const double energy = 2.5 * std::max({in, out, 100.});
            std::vector<double> point(4 * legs + 2, -1.);
            random_point(random, legs, nin, masses, energy, 1, point.data());
            to_partonic_frame(point.data(), legs, nin);
            point[4 * legs] = nin == 1 ? point[0] : point[0] + point[4];
            points.push_back(point);
        }
        return points;
    }

    Process& _process;
    FksWorkerHeader* _header;
    // the blocks and configurations the process has evaluated at the fixed points
    std::set<std::pair<int, int>> _warm;
};

void collect_exited_workers();

// The workers of a process
class Pool {
public:
    explicit Pool(
        const std::string& directory,
        const std::string& tables_path,
        const std::string& tables,
        const std::string& card
    ) :
        process(directory, tables_path, tables, card) {}

    // function(worker) with a worker that nobody else uses meanwhile
    template <typename Function>
    void with_worker(Function function) {
        std::unique_ptr<ProviderWorker> worker;
        {
            // the one used last, so that those not needed end after a while
            std::lock_guard<std::mutex> lock(_mutex);
            if (!_idle.empty()) {
                worker = std::move(_idle.back());
                _idle.pop_back();
            }
        }
        if (!worker) {
            worker = std::make_unique<ProviderWorker>(process);
        }
        function(*worker);
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _idle.push_back(std::move(worker));
        }
        collect_exited_workers();
    }

    // end the idle workers
    void end_idle() {
        std::vector<std::unique_ptr<ProviderWorker>> ended;
        std::lock_guard<std::mutex> lock(_mutex);
        // they are destroyed after the lock, since that waits for the processes
        ended.swap(_idle);
    }

    // drop the idle workers whose process has exited
    void collect_exited() {
        std::lock_guard<std::mutex> lock(_mutex);
        _idle.erase(
            std::remove_if(
                _idle.begin(),
                _idle.end(),
                [](const auto& worker) { return worker->finished(); }
            ),
            _idle.end()
        );
    }

    Process process;

private:
    std::mutex _mutex;
    std::vector<std::unique_ptr<ProviderWorker>> _idle;
};

// The pools of the library, by the key of find_pool
struct Pools {
    std::mutex mutex;
    std::map<std::string, std::weak_ptr<Pool>> pools;
};

Pools& all_pools() {
    static Pools instance;
    return instance;
}

std::vector<std::shared_ptr<Pool>> open_pools() {
    std::vector<std::shared_ptr<Pool>> result;
    Pools& all = all_pools();
    std::lock_guard<std::mutex> lock(all.mutex);
    for (const auto& [key, pool] : all.pools) {
        if (auto shared = pool.lock()) {
            result.push_back(std::move(shared));
        }
    }
    return result;
}

// Every ten seconds at most, collect the processes that have exited after being idle.
// They are zombies until then, so this includes the directories that are not called any
// more.
void collect_exited_workers() {
    static std::mutex mutex;
    static std::chrono::steady_clock::time_point next;
    {
        std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
        const auto now = std::chrono::steady_clock::now();
        if (!lock || now < next) {
            return;
        }
        next = now + std::chrono::seconds(10);
    }
    for (const auto& pool : open_pools()) {
        pool->collect_exited();
    }
}

// The pool of a subprocess for a param_card, with the instances that use it
std::shared_ptr<Pool> find_pool(
    const std::string& directory,
    const std::string& tables_path,
    const std::string& card_path
) {
    const std::string tables = read_file(tables_path);
    const std::string card = read_file(card_path);
    // another run can have compiled the Fortran again
    struct stat info = {};
    stat((directory + "/fks_provider").c_str(), &info);
    const std::string key = tables_path + '\n' + std::to_string(info.st_ino) + '\n' +
        std::to_string(info.st_mtime) + '\n' + tables + '\n' + card;
    Pools& all = all_pools();
    std::lock_guard<std::mutex> lock(all.mutex);
    std::shared_ptr<Pool> pool = all.pools[key].lock();
    if (!pool) {
        pool = std::make_shared<Pool>(directory, tables_path, tables, card);
        all.pools[key] = pool;
    }
    return pool;
}

// ---- the matrix elements

enum class Kind {
    born, // born, born_plain and born_mcatnlo, with other keys
    color_flows,
    real,
    loop,
    extra,
    scale,
    ew_sudakov
};

using InputKeys = std::array<bool, UMAMI_INPUT_KEY_COUNT>;
using OutputKeys = std::array<bool, UMAMI_OUTPUT_KEY_COUNT>;

// The matrix element of a library
struct Element {
    std::string directory, name, tables_path;
    Kind kind = Kind::born;
    // the real matrix element or the extra counterterm
    int index = 0;
    int particles = 0;
    // the metadata of the library
    std::map<UmamiMetaKey, int> counts;
    std::vector<int> color_representations;
    InputKeys supported_inputs{}, required_inputs{};
    OutputKeys supported_outputs{};
};

struct Instance {
    const Element& element;
    std::shared_ptr<Pool> pool;
};

// The matrix element of a library, whose name begins with class<k>_ for a
// flavor class of a directory with merged flavors (ProviderLibraries)
std::unique_ptr<Element>
make_element(const std::string& directory, const std::string& library_name) {
    auto element = std::make_unique<Element>();
    element->directory = directory;
    std::string name = library_name, flavor_class;
    if (name.rfind("class", 0) == 0) {
        const std::size_t end = name.find('_');
        flavor_class = "_" + name.substr(0, end);
        name = name.substr(end + 1);
    }
    element->name = name;
    element->tables_path =
        directory + "/fks_provider_libraries" + flavor_class + ".dat";
    const Tables tables(read_file(element->tables_path));
    const std::size_t underscore = name.rfind('_');
    const std::string base = name.substr(0, underscore);
    const bool numbered = base == "real" || base == "extra";
    if (numbered) {
        element->index = std::stoi(name.substr(underscore + 1));
    }
    const int legs = tables.integer("particles") - 1;
    element->particles = base == "real" || name == "scale" ? legs + 1 : legs;
    auto& counts = element->counts;
    std::vector<UmamiInputKey> required{UMAMI_IN_MOMENTA}, optional;
    std::vector<UmamiOutputKey> outputs;
    const std::vector<UmamiInputKey> spin{UMAMI_IN_SPIN_LEGS, UMAMI_IN_SPIN_VECTORS};
    const std::string suffix = std::to_string(element->index);
    if (name == "scale" || name == "born_scale") {
        element->kind = Kind::scale;
        // the other inputs of a CustomFunction
        optional = {UMAMI_IN_PARTICLE_COUNT, UMAMI_IN_PDG_IDS};
        outputs = {UMAMI_OUT_REN_SCALE, UMAMI_OUT_FACT_SCALE_1, UMAMI_OUT_FACT_SCALE_2};
    } else {
        required.push_back(UMAMI_IN_ALPHA_S);
        required.push_back(UMAMI_IN_G_EW);
    }
    if (name == "born" || name == "born_plain" || name == "born_mcatnlo") {
        element->color_representations = tables.integers("color_representations");
        counts[UMAMI_META_DIAGRAM_COUNT] = tables.numbers("channel_indices").size();
        counts[UMAMI_META_SQUARED_ORDER_COUNT] =
            tables.numbers("born_positions").size();
        outputs = {UMAMI_OUT_SQUARED_ORDERS, UMAMI_OUT_DIAGRAM_AMP2};
        if (tables.integer("color_pairs") > 0) {
            outputs.push_back(UMAMI_OUT_COLOR_CORRELATED);
        }
        if (name != "born_plain") {
            optional = spin;
            outputs.push_back(UMAMI_OUT_SPIN_CORRELATED);
        }
        if (name == "born_mcatnlo") {
            counts[UMAMI_META_COLOR_COUNT] = tables.integer("color_flows");
            outputs.push_back(UMAMI_OUT_COLOR_FLOW_WEIGHTS);
        }
    } else if (name == "color_flows") {
        element->kind = Kind::color_flows;
        counts[UMAMI_META_COLOR_COUNT] = tables.integer("color_flows");
        outputs = {UMAMI_OUT_COLOR_FLOW_WEIGHTS};
    } else if (base == "real" && tables.has("real_" + suffix)) {
        element->kind = Kind::real;
        counts[UMAMI_META_SQUARED_ORDER_COUNT] = tables.numbers("nlo_positions").size();
        outputs = {UMAMI_OUT_SQUARED_ORDERS};
    } else if (name == "loop") {
        element->kind = Kind::loop;
        required.push_back(UMAMI_IN_SCALE);
        optional = {UMAMI_IN_RANDOM_HELICITY};
        counts[UMAMI_META_SQUARED_ORDER_COUNT] = tables.numbers("nlo_positions").size();
        outputs = {UMAMI_OUT_LOOP, UMAMI_OUT_LOOP_RETURN_CODE, UMAMI_OUT_LOOP_ACCURACY};
    } else if (base == "extra" && tables.has("extra_" + suffix)) {
        element->kind = Kind::extra;
        optional = spin;
        counts[UMAMI_META_SQUARED_ORDER_COUNT] =
            tables.numbers("extra_" + suffix + "_positions").size();
        outputs = {UMAMI_OUT_SQUARED_ORDERS, UMAMI_OUT_SPIN_CORRELATED};
    } else if (name == "ew_sudakov" && tables.has("helicity_count")) {
        element->kind = Kind::ew_sudakov;
        counts[UMAMI_META_HELICITY_COUNT] = tables.integer("helicity_count");
        counts[UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT] =
            std::max(tables.integer("interference_count"), 1);
        outputs = {
            UMAMI_OUT_EW_SUDAKOV_DIAGONAL,
            UMAMI_OUT_EW_SUDAKOV_LO2,
            UMAMI_OUT_EW_SUDAKOV_DERIVATIVES,
            UMAMI_OUT_EW_SUDAKOV_INTERFERENCE
        };
    } else if (element->kind != Kind::scale) {
        throw std::runtime_error("no matrix element " + name + " of " + directory);
    }
    for (UmamiInputKey key : required) {
        element->supported_inputs[key] = element->required_inputs[key] = true;
    }
    for (UmamiInputKey key : optional) {
        element->supported_inputs[key] = true;
    }
    for (UmamiOutputKey key : outputs) {
        element->supported_outputs[key] = true;
    }
    return element;
}

// The arguments of a call of umami_matrix_element by key, null where not given
class Call {
public:
    std::size_t count, stride, offset;
    std::array<const void*, UMAMI_INPUT_KEY_COUNT> inputs{};
    std::array<void*, UMAMI_OUTPUT_KEY_COUNT> outputs{};

    const double* input(UmamiInputKey key) const {
        return static_cast<const double*>(inputs[key]);
    }
    bool wants(UmamiOutputKey key) const { return outputs[key] != nullptr; }
    // the value i of an output of a point
    double& output(UmamiOutputKey key, std::size_t i, std::size_t point) const {
        return static_cast<double*>(outputs[key])[stride * i + offset + point];
    }
};

[[noreturn]] void refuse(const Element& element, const std::string& message) {
    throw std::runtime_error(
        element.name + " of " + element.directory + ": " + message
    );
}

class Evaluation {
public:
    Evaluation(const Instance& instance, const Call& call) :
        _element(instance.element),
        _pool(*instance.pool),
        _process(instance.pool->process),
        _tables(instance.pool->process.tables),
        _call(call),
        _momenta(call.count * 4 * legs()),
        _boosts(call.count) {
        const double* momenta = call.input(UMAMI_IN_MOMENTA);
        const std::size_t particles = _element.particles;
        for (std::size_t i = 0; i < call.count; ++i) {
            // (the reference scale of the user at the Born takes a last particle
            // without momentum, as the soft counter-event)
            double* p = _momenta.data() + 4 * legs() * i;
            for (std::size_t leg = 0; leg < particles; ++leg) {
                for (std::size_t mu = 0; mu < 4; ++mu) {
                    p[4 * leg + mu] =
                        momenta[call.stride * (particles * mu + leg) + call.offset + i];
                }
            }
            _boosts[i] = to_partonic_frame(p, legs(), _process.incoming);
        }
    }

    void run() {
        if (_element.kind != Kind::scale) {
            check_couplings();
        }
        switch (_element.kind) {
        case Kind::born:
            born();
            break;
        case Kind::color_flows:
            evaluate(
                {FKS_BORN, _process.first_configuration},
                all(),
                [&](std::size_t point, const double* row) { color_flows(point, row); }
            );
            break;
        case Kind::real:
            real();
            break;
        case Kind::loop:
            loop();
            break;
        case Kind::extra:
            extra();
            break;
        case Kind::scale:
            evaluate({FKS_SCALE}, all(), [&](std::size_t point, const double* row) {
                for (UmamiOutputKey key :
                     {UMAMI_OUT_REN_SCALE,
                      UMAMI_OUT_FACT_SCALE_1,
                      UMAMI_OUT_FACT_SCALE_2}) {
                    if (_call.wants(key)) {
                        _call.output(key, 0, point) = row[0];
                    }
                }
            });
            break;
        case Kind::ew_sudakov:
            ew_sudakov();
            break;
        }
    }

private:
    int legs() const {
        return _element.kind == Kind::scale ? _process.real_legs : _element.particles;
    }

    std::vector<std::size_t> all() const {
        std::vector<std::size_t> points(_call.count);
        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i] = i;
        }
        return points;
    }

    // the blocks are those at g_s = 1 and at e of the model, whose power per order
    // gives other g_ew
    void check_couplings() {
        const double* alpha_s = _call.input(UMAMI_IN_ALPHA_S);
        const double* g_ew = _call.input(UMAMI_IN_G_EW);
        const double e = _tables.numbers("e").at(0);
        _coupling_ratios.resize(_call.count);
        bool other = false;
        for (std::size_t i = 0; i < _call.count; ++i) {
            if (std::abs(alpha_s[_call.offset + i] - unit_alpha_s) >
                1e-12 * unit_alpha_s) {
                refuse(
                    _element, "the blocks are those at g_s = 1, alpha_s = 1 / (4 pi)"
                );
            }
            const double g = g_ew[_call.offset + i];
            _coupling_ratios[i] = g == e ? 1. : g / e;
            other |= g != e;
        }
        if (!other) {
            return;
        }
        if (_element.kind == Kind::color_flows || _element.kind == Kind::ew_sudakov ||
            _call.wants(UMAMI_OUT_COLOR_FLOW_WEIGHTS)) {
            refuse(_element, "the weights are those at g_ew = e of the model");
        }
        if (!_tables.has("born_e_powers")) {
            refuse(
                _element, "without powers of e in the split orders g_ew has to be e"
            );
        }
    }

    // (g_ew / e) to the powers of e of the orders at a point
    double coupling_factor(
        std::size_t point, const std::vector<int>& powers, std::size_t order
    ) const {
        const double ratio = _coupling_ratios[point];
        return ratio == 1. ? 1. : std::pow(ratio, powers[order]);
    }
    std::vector<int> e_powers(const std::string& orders) const {
        return _tables.has(orders + "_e_powers")
            ? _tables.integers(orders + "_e_powers")
            : std::vector<int>{};
    }

    // evaluate a request at the points, use(point, row of outputs) for each; the
    // seconds of the call go to the statistics of the block
    template <typename Use>
    void
    evaluate(const Request& request, const std::vector<std::size_t>& points, Use use) {
        if (points.empty()) {
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        std::size_t requests = 0;
        _pool.with_worker([&](ProviderWorker& worker) {
            const std::size_t capacity = worker.begin(request);
            for (std::size_t first = 0; first < points.size(); first += capacity) {
                const std::size_t size = std::min(capacity, points.size() - first);
                for (std::size_t row = 0; row < size; ++row) {
                    const std::size_t point = points[first + row];
                    double* input = worker.input(row);
                    std::copy_n(&_momenta[4 * legs() * point], 4 * legs(), input);
                    if (request.block == FKS_VIRTUAL) {
                        const double* helicity = _call.input(UMAMI_IN_RANDOM_HELICITY);
                        input[4 * legs()] =
                            _call.input(UMAMI_IN_SCALE)[_call.offset + point];
                        input[4 * legs() + 1] =
                            helicity ? helicity[_call.offset + point] : -1.;
                    }
                }
                worker.evaluate(size);
                for (std::size_t row = 0; row < size; ++row) {
                    use(points[first + row], worker.output(row));
                }
                ++requests;
            }
        });
        const std::chrono::duration<double> seconds =
            std::chrono::steady_clock::now() - start;
        Statistics& all = statistics(_element.tables_path);
        std::lock_guard<std::mutex> lock(all.mutex);
        auto add = [&](Statistics::Name name, double evaluations, double time) {
            double* entry = all.calls[name];
            entry[Statistics::requests] += requests;
            entry[Statistics::points] += points.size();
            entry[Statistics::evaluations] += evaluations;
            entry[Statistics::seconds] += time;
        };
        switch (request.block) {
        case FKS_REAL:
            add(Statistics::real, points.size(), seconds.count());
            break;
        case FKS_BORN:
        case FKS_EXTRA:
            add(Statistics::born, points.size(), seconds.count());
            if (!request.pairs.empty()) {
                // their time is in that of the Born
                add(Statistics::links, points.size() * (request.pairs.size() / 2), 0);
            }
            break;
        case FKS_VIRTUAL:
            add(Statistics::loop, points.size(), seconds.count());
            break;
        case FKS_EW_SUDAKOV:
            add(Statistics::ew_sudakov, points.size(), seconds.count());
            break;
        }
    }

    // the leg of the spin correlation of each point, -1 for none
    std::vector<int> spin_legs() const {
        std::vector<int> legs(_call.count, -1);
        const int* input = static_cast<const int*>(_call.inputs[UMAMI_IN_SPIN_LEGS]);
        if (!input) {
            return legs;
        }
        for (std::size_t i = 0; i < _call.count; ++i) {
            legs[i] = input[_call.offset + i];
            if (input[_call.stride + _call.offset + i] != -1) {
                refuse(_element, "one spin leg at most");
            }
        }
        return legs;
    }

    // The spin-correlated Born of a leg for the vector of a point, from the Born and
    // its azimuthal part: B / 2 + Re(phase A) times the square of the transverse part
    class SpinCorrelation {
    public:
        SpinCorrelation(const Evaluation& evaluation, std::size_t point, int leg) :
            _polarization(
                &evaluation._momenta[4 * (evaluation.legs() * point + leg)],
                evaluation.spin_vector(point).data()
            ) {
            if (leg < evaluation._process.incoming) {
                _polarization.phase = std::conj(_polarization.phase);
            }
        }
        double operator()(double born, std::complex<double> azimuthal) const {
            return _polarization.transverse *
                (born / 2 + (_polarization.phase * azimuthal).real());
        }

    private:
        Polarization _polarization;
    };

    // the vector of the first spin slot in the partonic frame
    Momentum spin_vector(std::size_t point) const {
        const double* vectors = _call.input(UMAMI_IN_SPIN_VECTORS);
        Momentum vector;
        for (std::size_t mu = 0; mu < 4; ++mu) {
            vector[mu] = vectors[2 * _call.stride * mu + _call.offset + point];
        }
        _boosts[point].apply(vector.data());
        return vector;
    }

    void color_flows(std::size_t point, const double* row) {
        for (int i = 0; i < _process.flows; ++i) {
            _call.output(UMAMI_OUT_COLOR_FLOW_WEIGHTS, i, point) =
                row[_process.flow_offset() + i];
        }
    }

    void born() {
        const std::vector<int> positions = _tables.integers("born_positions");
        const std::vector<int> channel_indices = _tables.integers("channel_indices");
        const std::vector<int> powers = e_powers("born");
        const std::size_t orders = positions.size();
        const std::vector<int> spin_leg = spin_legs();
        // the points by the configuration that has the azimuthal part of their leg
        std::map<int, std::vector<std::size_t>> groups;
        std::map<int, std::vector<int>> spin;
        for (int leg : std::set<int>(spin_leg.begin(), spin_leg.end())) {
            if (leg < 0) {
                continue;
            }
            const std::string name = "spin_" + std::to_string(leg);
            if (!_tables.has(name)) {
                refuse(
                    _element,
                    "no spin correlation of leg " + std::to_string(leg) +
                        ", the mother of no configuration with a gluon or a photon"
                );
            }
            spin[leg] = _tables.integers(name);
        }
        const int plain = _tables.integer("born_configuration");
        for (std::size_t i = 0; i < _call.count; ++i) {
            groups[spin_leg[i] < 0 ? plain : spin[spin_leg[i]][0]].push_back(i);
        }

        // the linked Borns of some pairs of coloured legs, (m, n, pair) of a
        // configuration, zero for the orders without a QCD correction
        const bool color = _call.wants(UMAMI_OUT_COLOR_CORRELATED);
        const std::vector<int> link_positions = _tables.integers("link_positions");
        auto linked_borns =
            [&](const std::vector<int>& links, std::size_t point, const double* row) {
                for (std::size_t l = 0; l < links.size() / 3; ++l) {
                    for (std::size_t o = 0; o < orders; ++o) {
                        const int position = link_positions[o];
                        if (position >= 0) {
                            _call.output(
                                UMAMI_OUT_COLOR_CORRELATED,
                                o + orders * links[3 * l + 2],
                                point
                            ) = row[_process.link_offset() + l * _process.positions +
                                    position] *
                                coupling_factor(point, powers, o);
                        }
                    }
                }
            };
        if (color) {
            const std::size_t values = orders * _tables.integer("color_pairs");
            for (std::size_t v = 0; v < values; ++v) {
                std::fill_n(
                    &_call.output(UMAMI_OUT_COLOR_CORRELATED, v, 0), _call.count, 0.
                );
            }
        }

        for (const auto& [configuration, points] : groups) {
            // the configurations that emit a gluon have the links of all pairs
            const std::string all_links = "links_" + std::to_string(configuration);
            std::vector<int> links;
            if (color && _tables.has(all_links)) {
                links = _tables.integers(all_links);
            }
            evaluate(
                request(configuration, links),
                points,
                [&](std::size_t point, const double* row) {
                    const int leg = spin_leg[point];
                    std::unique_ptr<SpinCorrelation> correlation;
                    if (leg >= 0 && _call.wants(UMAMI_OUT_SPIN_CORRELATED)) {
                        correlation =
                            std::make_unique<SpinCorrelation>(*this, point, leg);
                    }
                    for (std::size_t o = 0; o < orders; ++o) {
                        const double value = row[positions[o]];
                        const double factor = coupling_factor(point, powers, o);
                        if (_call.wants(UMAMI_OUT_SQUARED_ORDERS)) {
                            _call.output(UMAMI_OUT_SQUARED_ORDERS, o, point) =
                                value * factor;
                        }
                        if (_call.wants(UMAMI_OUT_SPIN_CORRELATED)) {
                            // spin[leg]: configuration, mother, position per order, -1
                            // for an order without the correction
                            _call.output(UMAMI_OUT_SPIN_CORRELATED, o, point) =
                                correlation && spin[leg][2 + o] >= 0
                                ? (*correlation)(
                                      value,
                                      _process.part(
                                          row + _process.part_offset(),
                                          spin[leg][1],
                                          1,
                                          spin[leg][2 + o]
                                      )
                                  ) *
                                    factor
                                : 0.;
                        }
                    }
                    if (_call.wants(UMAMI_OUT_DIAGRAM_AMP2)) {
                        for (std::size_t i = 0; i < channel_indices.size(); ++i) {
                            _call.output(UMAMI_OUT_DIAGRAM_AMP2, i, point) =
                                row[_process.amp2_offset() + channel_indices[i]];
                        }
                    }
                    if (_call.wants(UMAMI_OUT_COLOR_FLOW_WEIGHTS)) {
                        color_flows(point, row);
                    }
                    linked_borns(links, point, row);
                }
            );
            if (color && links.empty()) {
                // otherwise from the configurations that have them together
                for (int c : _tables.integers("link_configurations")) {
                    const auto some =
                        _tables.integers("some_links_" + std::to_string(c));
                    evaluate(
                        request(c, some),
                        points,
                        [&](std::size_t point, const double* row) {
                            linked_borns(some, point, row);
                        }
                    );
                }
            }
        }
    }

    static Request request(int configuration, const std::vector<int>& links) {
        Request result{FKS_BORN, configuration};
        for (std::size_t l = 0; l < links.size() / 3; ++l) {
            result.pairs.push_back(links[3 * l]);
            result.pairs.push_back(links[3 * l + 1]);
        }
        return result;
    }

    void real() {
        const std::vector<int> positions = _tables.integers("nlo_positions");
        const std::vector<int> powers = e_powers("nlo");
        const int configuration =
            _tables.integer("real_" + std::to_string(_element.index));
        evaluate(
            {FKS_REAL, configuration},
            all(),
            [&](std::size_t point, const double* row) {
                for (std::size_t o = 0; o < positions.size(); ++o) {
                    _call.output(UMAMI_OUT_SQUARED_ORDERS, o, point) =
                        row[positions[o]] * coupling_factor(point, powers, o);
                }
            }
        );
    }

    void loop() {
        const std::vector<int> positions = _tables.integers("nlo_positions");
        const std::vector<int> powers = e_powers("nlo");
        const std::size_t orders = positions.size();
        double counts[4] = {};
        evaluate({FKS_VIRTUAL}, all(), [&](std::size_t point, const double* row) {
            const int code = static_cast<int>(row[0]);
            // for the statistics: stable, rescued, an accuracy not established or not
            // reached, failed
            int status = code < 0 ? 3 : code / 100 == 2 ? 0 : code / 100 == 3 ? 1 : 2;
            for (std::size_t o = 0; o < orders; ++o) {
                const double* values = row + 2 + 4 * positions[o];
                const bool good = std::isfinite(values[0]) &&
                    std::isfinite(values[1]) && std::isfinite(values[2]) &&
                    !(values[3] > worst_accuracy);
                if (!good) {
                    status = 3;
                }
                if (_call.wants(UMAMI_OUT_LOOP_ACCURACY)) {
                    _call.output(UMAMI_OUT_LOOP_ACCURACY, o + 1, point) =
                        code < 0 ? -1 : values[3];
                }
                if (_call.wants(UMAMI_OUT_LOOP)) {
                    const double factor = coupling_factor(point, powers, o);
                    for (std::size_t k = 0; k < 3; ++k) {
                        const bool keep = std::isfinite(values[k]) && (good || k > 0);
                        _call.output(UMAMI_OUT_LOOP, o + orders * k, point) =
                            keep ? values[k] * factor : 0.;
                    }
                }
            }
            if (_call.wants(UMAMI_OUT_LOOP_RETURN_CODE)) {
                static_cast<int*>(
                    _call.outputs[UMAMI_OUT_LOOP_RETURN_CODE]
                )[_call.offset + point] = code;
            }
            if (_call.wants(UMAMI_OUT_LOOP_ACCURACY)) {
                _call.output(UMAMI_OUT_LOOP_ACCURACY, 0, point) =
                    code < 0 ? -1 : row[1];
            }
            ++counts[status];
        });
        Statistics& all_calls = statistics(_element.tables_path);
        std::lock_guard<std::mutex> lock(all_calls.mutex);
        for (int i = 0; i < 4; ++i) {
            all_calls.loop_status[i] += counts[i];
        }
    }

    void extra() {
        const std::string name = "extra_" + std::to_string(_element.index);
        // per order the position of the counterterm, -1 beyond the NLO orders
        const std::vector<int> positions = _tables.integers(name + "_positions");
        const std::vector<int> powers = e_powers(name);
        // configuration, split order of the counterterm and factor
        const std::vector<double>& data = _tables.numbers(name);
        const int configuration = static_cast<int>(data.at(0));
        const int split_order = static_cast<int>(data.at(1));
        const double identical = data.at(2);
        const std::vector<int> spin_leg = spin_legs();
        evaluate(
            {FKS_EXTRA, configuration},
            all(),
            [&](std::size_t point, const double* row) {
                const int leg = spin_leg[point];
                std::unique_ptr<SpinCorrelation> correlation;
                if (leg >= 0 && _call.wants(UMAMI_OUT_SPIN_CORRELATED)) {
                    correlation = std::make_unique<SpinCorrelation>(*this, point, leg);
                }
                for (std::size_t o = 0; o < positions.size(); ++o) {
                    double value = 0;
                    std::complex<double> azimuthal = 0;
                    if (positions[o] >= 0) {
                        value = identical *
                            _process.part(row, split_order, 0, positions[o]).real();
                        azimuthal = identical *
                            _process.part(row, split_order, 1, positions[o]);
                    }
                    const double factor = coupling_factor(point, powers, o);
                    if (_call.wants(UMAMI_OUT_SQUARED_ORDERS)) {
                        _call.output(UMAMI_OUT_SQUARED_ORDERS, o, point) =
                            value * factor;
                    }
                    if (_call.wants(UMAMI_OUT_SPIN_CORRELATED)) {
                        _call.output(UMAMI_OUT_SPIN_CORRELATED, o, point) = correlation
                            ? (*correlation)(value, azimuthal) * factor
                            : 0.;
                    }
                }
            }
        );
    }

    void ew_sudakov() {
        const std::size_t h = _tables.integer("helicity_count");
        const std::size_t t = _tables.integer("interference_count");
        const std::size_t t_out = std::max<std::size_t>(t, 1);
        // the blocks of the Born, whose identical-particle factor is that of their base
        // amplitude, at the first configuration
        const Request request{FKS_EW_SUDAKOV, _process.first_configuration};
        evaluate(request, all(), [&](std::size_t point, const double* row) {
            for (std::size_t i = 0; i < h; ++i) {
                const double* values = row + 8 * i;
                if (_call.wants(UMAMI_OUT_EW_SUDAKOV_DIAGONAL)) {
                    _call.output(UMAMI_OUT_EW_SUDAKOV_DIAGONAL, i, point) = values[0];
                }
                if (_call.wants(UMAMI_OUT_EW_SUDAKOV_LO2)) {
                    _call.output(UMAMI_OUT_EW_SUDAKOV_LO2, i, point) = values[1];
                }
                for (std::size_t j = 0;
                     j < 6 && _call.wants(UMAMI_OUT_EW_SUDAKOV_DERIVATIVES);
                     ++j) {
                    _call.output(UMAMI_OUT_EW_SUDAKOV_DERIVATIVES, i + h * j, point) =
                        values[2 + j];
                }
                for (std::size_t j = 0;
                     j < 2 * t_out && _call.wants(UMAMI_OUT_EW_SUDAKOV_INTERFERENCE);
                     ++j) {
                    // interference j / 2, real or imaginary part
                    _call.output(
                        UMAMI_OUT_EW_SUDAKOV_INTERFERENCE,
                        i + h * (j / 2 + t_out * (j % 2)),
                        point
                    ) = t > 0 ? row[8 * h + 2 * t * i + j] : 0.;
                }
            }
        });
    }

    const Element& _element;
    Pool& _pool;
    Process& _process;
    const Tables& _tables;
    const Call& _call;
    // (E, px, py, pz) per leg and point in the partonic frame, and the boosts to it
    std::vector<double> _momenta;
    std::vector<Boost> _boosts;
    std::vector<double> _coupling_ratios;
};

// ---- the interface

void* open_element(const char* directory, const char* name) {
    void* element = nullptr;
    guarded(title, [&] {
        element = make_element(directory, name).release();
        return UMAMI_SUCCESS;
    });
    return element;
}

void close_element(void* element) { delete static_cast<Element*>(element); }

UmamiStatus get_meta(void* element, UmamiMetaKey key, void* result) {
    const Element& self = *static_cast<Element*>(element);
    switch (key) {
    case UMAMI_META_DEVICE:
        *static_cast<UmamiDevice*>(result) = UMAMI_DEVICE_CPU;
        return UMAMI_SUCCESS;
    case UMAMI_META_PARTICLE_COUNT:
        *static_cast<int*>(result) = self.particles;
        return UMAMI_SUCCESS;
    case UMAMI_META_ABI_MAJOR_VERSION:
        *static_cast<int*>(result) = UMAMI_MAJOR_VERSION;
        return UMAMI_SUCCESS;
    case UMAMI_META_ABI_MINOR_VERSION:
        *static_cast<int*>(result) = UMAMI_MINOR_VERSION;
        return UMAMI_SUCCESS;
    case UMAMI_META_COLOR_REPRESENTATIONS:
        if (self.color_representations.empty()) {
            return UMAMI_ERROR_UNSUPPORTED_META;
        }
        std::copy(
            self.color_representations.begin(),
            self.color_representations.end(),
            static_cast<int*>(result)
        );
        return UMAMI_SUCCESS;
    default: {
        auto found = self.counts.find(key);
        if (found == self.counts.end()) {
            return UMAMI_ERROR_UNSUPPORTED_META;
        }
        *static_cast<int*>(result) = found->second;
        return UMAMI_SUCCESS;
    }
    }
}

template <auto Keys>
UmamiStatus get_keys(void* element, bool const** keys, int* count) {
    const auto& table = static_cast<Element*>(element)->*Keys;
    *keys = table.data();
    *count = table.size();
    return UMAMI_SUCCESS;
}

UmamiStatus
initialize(void* element, UmamiHandle* handle, char const* param_card_path) {
    return guarded(title, [&] {
        const Element& self = *static_cast<Element*>(element);
        *handle = new Instance{
            self, find_pool(self.directory, self.tables_path, param_card_path)
        };
        return UMAMI_SUCCESS;
    });
}

UmamiStatus matrix_element(
    UmamiHandle handle,
    size_t count,
    size_t stride,
    size_t offset,
    size_t input_count,
    UmamiInputKey const* input_keys,
    void const* const* inputs,
    size_t output_count,
    UmamiOutputKey const* output_keys,
    void* const* outputs
) {
    const Instance& instance = *static_cast<Instance*>(handle);
    const Element& element = instance.element;
    Call call{count, stride, offset};
    for (std::size_t i = 0; i < input_count; ++i) {
        const int key = input_keys[i];
        if (key < 0 || key >= UMAMI_INPUT_KEY_COUNT || !element.supported_inputs[key]) {
            return UMAMI_ERROR_UNSUPPORTED_INPUT;
        }
        call.inputs[key] = inputs[i];
    }
    for (std::size_t i = 0; i < output_count; ++i) {
        const int key = output_keys[i];
        if (key < 0 || key >= UMAMI_OUTPUT_KEY_COUNT ||
            !element.supported_outputs[key]) {
            return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
        }
        call.outputs[key] = outputs[i];
    }
    for (std::size_t key = 0; key < element.required_inputs.size(); ++key) {
        if (element.required_inputs[key] && !call.inputs[key]) {
            return UMAMI_ERROR_MISSING_INPUT;
        }
    }
    const bool legs = call.inputs[UMAMI_IN_SPIN_LEGS],
               vectors = call.inputs[UMAMI_IN_SPIN_VECTORS];
    if (legs != vectors || (call.wants(UMAMI_OUT_SPIN_CORRELATED) && !legs)) {
        return UMAMI_ERROR_MISSING_INPUT;
    }
    if (count == 0 || output_count == 0) {
        return UMAMI_SUCCESS;
    }
    return guarded(title, [&] {
        Evaluation(instance, call).run();
        return UMAMI_SUCCESS;
    });
}

UmamiStatus free_instance(UmamiHandle handle) {
    delete static_cast<Instance*>(handle);
    return UMAMI_SUCCESS;
}

} // namespace

extern "C" {

const FksProviderApi* fks_provider_api() {
    static const FksProviderApi api{
        open_element,
        close_element,
        get_meta,
        get_keys<&Element::supported_inputs>,
        get_keys<&Element::required_inputs>,
        get_keys<&Element::supported_outputs>,
        initialize,
        matrix_element,
        free_instance
    };
    return &api;
}

// The requests, points, evaluations (points times pairs for the links) and
// seconds, summed over the threads, of the blocks of a subprocess, named by the
// path of its tables (fks_provider_libraries.dat of a P* directory), since the
// library was loaded: of the reals, the Borns, their links, the virtual and the
// Sudakov approximation, then the points of the virtual that were stable,
// stable at higher precision only, of an accuracy not established or not
// reached, and failed
void fks_provider_statistics(const char* tables, double* values) {
    Statistics& all = statistics(tables);
    std::lock_guard<std::mutex> lock(all.mutex);
    for (const auto& calls : all.calls) {
        values = std::copy(std::begin(calls), std::end(calls), values);
    }
    std::copy(std::begin(all.loop_status), std::end(all.loop_status), values);
}

// End the worker processes of a subprocess that are not in use. A later call
// starts others, which give the same values.
void fks_provider_end_workers(const char* tables) {
    for (const auto& pool : open_pools()) {
        if (pool->process.tables_path == tables) {
            pool->end_idle();
        }
    }
}
}
