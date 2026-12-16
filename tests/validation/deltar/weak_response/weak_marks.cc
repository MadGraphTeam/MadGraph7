// Weak-coupling mark response on ALL eligible S and H events of one sample.
// Public Pythia API only: DeltaRShower::first() and forcedPtMax().
//
// Input line (probes.dat from `weak_response.py prepare`):
//   row seed eA eB start orig_pt nlegs npart
//   nlegs x (id col acol e px py pz)   npart x (q a)
// where a_i = alloc_i * d_i / |raw| is the moved fraction of the selected
// event if partner i is marked. A partner is marked iff the trial pt exceeds
// max(q_i, forcedPtMax) (production guard). A retry marks nothing.
//
// Variants: 0 = nominal (production settings, running alpha_s),
//           k>=1 = fixed alpha_s = 0.118 * 2^-(k-1) (alphaSorder = 0).
// Seeds: index 0 is the ORIGINAL production seed, indices 1..R-1 are
// common random numbers shared by all variants of one row.
//
// Output (csv): row,variant,lambda,forced,R,g0,sum_g,sum_g2,n_marked,
//               n_retry,n_empty,pt0
// g0 = moved fraction at the original seed, sum over all R seeds otherwise.
// Seed block b uses seed indices rr = b*R .. b*R+R-1 (rr = 0 is the original
// seed); weak_response.py rejects blocks whose index ranges overlap.
// WEAK_NOGUARD=1 drops the production guard (control run only).
#include "Pythia8Plugins/DeltaRShower.h"
#include <algorithm>
#include <cstdlib>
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
struct Probe {
  long row = 0;
  int seed = 0, ncol = 0;
  double a, b, start, pt;
  std::vector<DeltaRLeg> legs;
  std::vector<double> q, w;
};

bool read(std::istream& in, Probe& v) {
  std::string line;
  if (!std::getline(in, line)) return false;
  std::istringstream s(line);
  int n, m;
  if (!(s >> v.row >> v.seed >> v.a >> v.b >> v.start >> v.pt >> n >> m)
      || n < 3 || m < 1 || v.seed < 1 || !(v.start > 0))
    throw std::runtime_error("bad probe header");
  v.legs.assign(n, {});
  v.ncol = 0;
  for (int j = 0; j < n; ++j) {
    DeltaRLeg& l = v.legs[j];
    if (!(s >> l.id >> l.col >> l.acol >> l.e >> l.px >> l.py >> l.pz))
      throw std::runtime_error("bad leg");
    if (j >= 2 && (l.col || l.acol)) ++v.ncol;
  }
  v.q.assign(m, 0.); v.w.assign(m, 0.);
  for (int i = 0; i < m; ++i)
    if (!(s >> v.q[i] >> v.w[i]) || !(v.q[i] > 0) || !(v.w[i] >= 0))
      throw std::runtime_error("bad partner");
  std::string extra;
  if (s >> extra) throw std::runtime_error("extra input");
  return true;
}

DeltaRShower& shower(const Probe& v, int variant) {
  using Key = std::tuple<double, double, int, int>;
  static std::map<Key, std::unique_ptr<DeltaRShower>> cache;
  auto& inst = cache[Key(v.a, v.b, v.ncol, variant)];
  if (inst) return *inst;
  if (variant == 0) {
    inst.reset(new DeltaRShower(v.a, v.b, v.ncol));
  } else {
    const double alpha = std::ldexp(0.118, -(variant - 1));
    std::ostringstream val;
    val << std::setprecision(17) << alpha;
    inst.reset(new DeltaRShower(v.a, v.b, v.ncol, {
      "SpaceShower:alphaSorder = 0", "TimeShower:alphaSorder = 0",
      "SpaceShower:alphaSvalue force = " + val.str(),
      "TimeShower:alphaSvalue force = " + val.str()}));
    Pythia& py = inst->pythiaObject();
    for (const std::string name : {"TimeShower", "SpaceShower"})
      if (std::abs(py.parm(name + ":alphaSvalue") - alpha) > 1e-12
          || py.mode(name + ":alphaSorder") != 0)
        throw std::runtime_error("coupling readback failed");
  }
  return *inst;
}
} // namespace

int main(int argc, char** argv) try {
  if (argc < 7 || argc > 9) {
    std::cerr << "usage: weak_marks in out R nfixed shard shards [block [vmin]]\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  std::ofstream out(argv[2]);
  const int R = std::stoi(argv[3]), nfixed = std::stoi(argv[4]);
  const int shard = std::stoi(argv[5]), shards = std::stoi(argv[6]);
  // Seed block b >= 1 holds R further common seeds and no original seed.
  const int block = argc >= 8 ? std::stoi(argv[7]) : 0;
  // Optional: only variants >= vmin (extra seeds for the small couplings).
  const int vmin = argc == 9 ? std::stoi(argv[8]) : 0;
  if (!in || !out || R < 1 || nfixed < 0 || shard < 0 || shard >= shards
      || block < 0 || block > 1000 || vmin < 0 || (block == 0 && vmin != 0))
    return 2;
  out << "row,variant,lambda,forced,R,g0,sum_g,sum_g2,n_marked,n_retry,"
         "n_empty,pt0\n" << std::setprecision(17);
  Probe v;
  long k = -1;
  while (read(in, v)) {
    if (++k % shards != shard) continue;
    const double forced = shower(v, 0).forcedPtMax(v.legs[0].id, v.legs[1].id);
    // Marking function: moved fraction of this event for a trial pt.
    std::vector<double> cut(v.q.size());
    // WEAK_NOGUARD=1: control without the production guard (cut = q only).
    static const bool noguard = std::getenv("WEAK_NOGUARD")
                                && std::string(std::getenv("WEAK_NOGUARD")) == "1";
    for (size_t i = 0; i < cut.size(); ++i)
      cut[i] = noguard ? v.q[i] : std::max(v.q[i], forced);
    auto g = [&](double pt) {
      double sum = 0.;
      for (size_t i = 0; i < cut.size(); ++i) if (pt > cut[i]) sum += v.w[i];
      return sum;
    };
    for (int var = vmin; var <= nfixed; ++var) {
      DeltaRShower& sh = shower(v, var);
      if (sh.forcedPtMax(v.legs[0].id, v.legs[1].id) != forced)
        throw std::runtime_error("forced bound depends on coupling");
      double g0 = 0., sg = 0., sg2 = 0., pt0 = -2.;
      int marked = 0, retry = 0, empty = 0;
      for (int r = 0; r < R; ++r) {
        const long rr = r + (long)block * R;
        const int seed = rr == 0 ? v.seed
          : 1 + int((1000003LL * v.row + 7919LL * rr + 123456789LL) % 899999999LL);
        double x = 0., pt = -2.;
        try {
          DeltaRTrial t = sh.first(v.legs, v.start, seed);
          pt = t.pt;
          if (t.kind == 0) ++empty;
          x = g(pt);
        } catch (const DeltaRShowerRetry&) { ++retry; }
        if (rr == 0) {
          g0 = x; pt0 = pt;
          if (var == 0 && std::abs(pt - v.pt) > 1e-12 * std::max(1., v.pt))
            throw std::runtime_error("original trial not reproduced, row "
                                     + std::to_string(v.row));
        }
        if (x > 0) ++marked;
        sg += x; sg2 += x * x;
      }
      out << v.row << ',' << var << ','
          << (var ? std::ldexp(1., -(var - 1)) : 0.) << ',' << forced << ','
          << R << ',' << g0 << ',' << sg << ',' << sg2 << ',' << marked << ','
          << retry << ',' << empty << ',' << pt0 << '\n';
    }
  }
  out.flush();
  return out ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
