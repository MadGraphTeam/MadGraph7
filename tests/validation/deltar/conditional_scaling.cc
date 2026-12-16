// Check the weak-coupling limit of the mark on the *actual* eligible
// negative H sample. This is a conditional response, not a new event run.
// Usage: conditional_scaling born.dat out.csv repeats offset [shard shards]
// Use distinct offset ranges of (number of input rows) * repeats per sample.
#include "Pythia8Plugins/DeltaRShower.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <tuple>
#include <vector>

using namespace Pythia8;

namespace {
struct State {
  std::string hash;
  int seed = 0, ncol = 0;
  double a, b, start, k, cut, pt, soft, born;
  std::vector<DeltaRLeg> legs;
  explicit State(const std::string& line) {
    std::istringstream row(line);
    int n;
    if (!(row >> hash >> n >> seed >> a >> b >> start >> k >> cut >> pt
           >> soft >> born) || hash.size() != 48 || n < 3 || n > 100 ||
        !(k > 0 && cut < start && cut > 0 && soft > 0 && pt >= 0))
      throw std::runtime_error("Bad probe input");
    legs.resize(n);
    for (int j = 0; j < n; ++j) {
      DeltaRLeg& leg = legs[j];
      if (!(row >> leg.id >> leg.col >> leg.acol >> leg.e
            >> leg.px >> leg.py >> leg.pz))
        throw std::runtime_error("Missing leg");
      if (j >= 2 && (leg.col || leg.acol)) ++ncol;
    }
    std::string extra;
    if (row >> extra) throw std::runtime_error("Extra probe input");
  }
};

DeltaRShower& shower(const State& v, int step) {
  using Key = std::tuple<double, double, int, int>;
  static std::map<Key, std::unique_ptr<DeltaRShower>> cache;
  auto& instance = cache[Key(v.a, v.b, v.ncol, step)];
  if (instance) return *instance;
  if (step < 0) {
    instance.reset(new DeltaRShower(v.a, v.b, v.ncol));
  } else {
    double alpha = std::ldexp(0.118, -step);
    std::ostringstream value;
    value << std::setprecision(17) << alpha;
    instance.reset(new DeltaRShower(v.a, v.b, v.ncol, {
      "SpaceShower:alphaSorder = 0", "TimeShower:alphaSorder = 0",
      "SpaceShower:alphaSvalue force = " + value.str(),
      "TimeShower:alphaSvalue force = " + value.str()}));
    Pythia& py = instance->pythiaObject();
    for (const std::string name : {"TimeShower", "SpaceShower"})
      if (std::abs(py.parm(name + ":alphaSvalue") - alpha) > 1.e-12
          || py.mode(name + ":alphaSorder") != 0)
        throw std::runtime_error("Shower coupling readback failed");
  }
  return *instance;
}
} // namespace

int main(int argc, char** argv) try {
  if (argc != 5 && argc != 7) return 2;
  std::ifstream input(argv[1]);
  std::ofstream out(argv[2]);
  const int repeats = std::stoi(argv[3]), offset = std::stoi(argv[4]);
  const int shard = argc == 7 ? std::stoi(argv[5]) : 0;
  const int shards = argc == 7 ? std::stoi(argv[6]) : 1;
  if (!input || !out || repeats < 1 || offset < 0 || shard < 0 ||
      shard >= shards) return 2;
  out << "hash,start,k,q,nominal_pt,soft_ratio,born_ratio,lambda,n,marked,"
         "isr,fsr,empty,retries,forced_pt_max,above_isr,above_fsr\n"
      << std::setprecision(17);
  std::string line;
  long long row = -1;
  while (std::getline(input, line)) {
    if (++row % shards != shard) continue;
    State v(line);
    // This checks the exchange of flavours, momenta, seeds and energy units.
    const double check = shower(v, -1).first(v.legs, v.start, v.seed).pt;
    const double bound = shower(v, -1).forcedPtMax(v.legs[0].id, v.legs[1].id);
    if (std::abs(check - v.pt) > 1.e-12 * std::max(1., v.pt)
        || (check > v.cut) != (v.pt > v.cut))
      throw std::runtime_error("Saved trial mismatch: " + v.hash);
    if (offset + (row + 1) * repeats > 900000000LL) return 2;
    for (int step = 0; step <= 6; ++step) {
      int isr = 0, fsr = 0, empty = 0, retries = 0;
      int aboveISR = 0, aboveFSR = 0;
      auto& trial = shower(v, step);
      if (trial.forcedPtMax(v.legs[0].id, v.legs[1].id) != bound)
        throw std::runtime_error("The threshold bound changed with alpha_s");
      // The same seed at every coupling, distinct across rows and repeats.
      for (int i = 0; i < repeats; ++i) {
        const int seed = 1 + (7919LL * (offset + row * repeats + i)) % 900000000LL;
        try {
          auto mark = trial.first(v.legs, v.start, seed);
          if (mark.kind == 0) ++empty;
          if (mark.pt > v.cut) {
            if (mark.kind == 1) ++isr;
            else if (mark.kind == 2) ++fsr;
            else throw std::runtime_error("Unexpected mark kind");
            if (mark.pt > bound) {
              if (mark.kind == 1) ++aboveISR;
              else ++aboveFSR;
            }
          }
        } catch (const DeltaRShowerRetry&) { ++retries; }
      }
      out << v.hash << ',' << v.start << ',' << v.k << ',' << v.cut << ','
          << v.pt << ',' << v.soft << ',' << v.born << ',' << std::ldexp(1., -step)
          << ',' << repeats << ',' << isr + fsr << ',' << isr << ',' << fsr
          << ',' << empty << ',' << retries << ',' << bound << ','
          << aboveISR << ',' << aboveFSR << '\n';
    }
  }
  out.flush();
  return input.eof() && out && row >= shard ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
