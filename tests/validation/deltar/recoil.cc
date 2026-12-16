// Isolated shower-backend check. Only the validation adapter below knows
// how to select the recoil option. No MG weights or MC terms are changed.
#include "Pythia8Plugins/DeltaRShower.h"
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <vector>

namespace {
using Leg = Pythia8::DeltaRLeg;
using Shower = Pythia8::DeltaRShower;

std::unique_ptr<Shower> makeTrial(int colours, bool local) {
  std::vector<std::string> settings;
  if (local) settings.emplace_back("TimeShower:globalRecoil = off");
  return std::make_unique<Shower>(6500., 6500., colours, settings);
}

struct State {
  const char* label;
  int colours;
  std::vector<Leg> legs;
};

struct Counts {
  int accepted[2] = {};
  int fsr[2] = {};
  int changed = 0;
};

void compare(std::ostream& out, const State& state) {
  const std::array<double,4> cuts{3., 10., 30., 60.};
  std::array<Counts,4> counts{};
  auto nominal = makeTrial(state.colours, false);
  auto local = makeTrial(state.colours, true);
  constexpr int n = 50000;
  int retries[2] = {};
  for (int i = 0; i < n; ++i) {
    bool above[4][2] = {};
    for (int b : {0,1}) {
      try {
        auto first = (b ? local : nominal)->first(state.legs, 100., 113+7919*i);
        for (size_t j = 0; j < cuts.size(); ++j) {
          above[j][b] = first.pt > cuts[j];
          counts[j].accepted[b] += above[j][b];
          counts[j].fsr[b] += above[j][b] && first.kind == 2;
        }
      } catch (const Pythia8::DeltaRShowerRetry&) {
        ++retries[b]; // A declined trial has a zero transfer.
      }
    }
    for (size_t j = 0; j < cuts.size(); ++j)
      counts[j].changed += above[j][0] != above[j][1];
  }
  for (size_t j = 0; j < cuts.size(); ++j) {
    const auto& c = counts[j];
    double d = double(c.accepted[1]-c.accepted[0])/n;
    double error = std::sqrt((double(c.changed)/n-d*d)/(n-1));
    out << state.label << ',' << cuts[j] << ',' << n << ',' << c.accepted[0]
        << ',' << c.accepted[1] << ',' << c.fsr[0] << ',' << c.fsr[1] << ','
        << retries[0] << ',' << retries[1] << ',' << c.changed << ',' << d
        << ',' << error << '\n';
  }
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ofstream out(argv[1]);
  if (!out) return 2;
  out << "state,q,n,nominal,local,fsr_nominal,fsr_local,retry_nominal,retry_local,"
         "changed,local_minus_nominal,error\n" << std::setprecision(10);
  compare(out, {"singlet", 0, {
    {2,501,0,100,0,0,100}, {-2,0,501,100,0,0,-100},
    {11,0,0,100,100,0,0}, {-11,0,0,100,-100,0,0}}});
  compare(out, {"qg", 2, {
    {2,501,0,200,0,0,200}, {21,502,501,200,0,0,-200},
    {2,503,0,200,200,0,0}, {21,502,503,200,-200,0,0}}});
  const double p = std::sqrt(225.*225. - 173.*173.);
  compare(out, {"tt", 2, {
    {21,501,502,225,0,0,225}, {21,503,501,225,0,0,-225},
    {6,503,0,225,p,0,0}, {-6,0,502,225,-p,0,0}}});
  return out.good() ? 0 : 1;
}
