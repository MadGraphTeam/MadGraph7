// Fixed-coupling diagnostic for the auxiliary first-emission probability.
// No matching, hard-event generation or tuning of the physical shower.
#include "Pythia8Plugins/DeltaRShower.h"
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>

using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ofstream out(argv[1]);
  if (!out) return 2;
  out << "state,alpha,q,n,marked,retries,probability,error\n" << std::setprecision(9);
  const int n = 50000;
  const std::vector<DeltaRLeg> singlet = {
    {2,501,0,50,0,0,50}, {-2,0,501,50,0,0,-50},
    {11,0,0,50,50,0,0}, {-11,0,0,50,-50,0,0}};
  const std::vector<DeltaRLeg> jets = {
    {2,501,0,200,0,0,200}, {21,502,501,200,0,0,-200},
    {2,503,0,200,200,0,0}, {21,502,503,200,-200,0,0}};
  for (int coloured : {0, 2}) {
    for (double a : {.12, .06, .03, .015, .0075, .00375}) {
      // Explicitly allow weak couplings below the tuning range. This
      // experiment uses fixed alpha_s for both competing shower types.
      DeltaRShower trial(6500., 6500., coloured, {
        "SpaceShower:alphaSorder = 0", "TimeShower:alphaSorder = 0",
        "SpaceShower:alphaSvalue force = " + std::to_string(a),
        "TimeShower:alphaSvalue force = " + std::to_string(a)});
      for (const char* name : {"SpaceShower", "TimeShower"}) {
        Pythia& shower = trial.pythiaObject();
        if (std::abs(shower.parm(std::string(name)+":alphaSvalue")-a) > 1.e-10
            || shower.mode(std::string(name)+":alphaSorder") != 0) return 3;
      }
      const std::array<double,3> cuts = {3., 10., 30.};
      std::array<int,3> count{};
      int retries = 0;
      for (int i = 0; i < n; ++i) {
        try {
          double pt = trial.first(coloured ? jets : singlet, 100., 113+7919*i).pt;
          for (size_t j = 0; j < cuts.size(); ++j) count[j] += pt > cuts[j];
        } catch (const DeltaRShowerRetry&) { ++retries; }
      }
      for (size_t j = 0; j < cuts.size(); ++j) {
        double p = double(count[j])/n;
        out << (coloured ? "qg" : "qqbar") << ',' << a << ',' << cuts[j]
            << ',' << n << ',' << count[j] << ',' << retries << ',' << p
            << ',' << std::sqrt(p*(1-p)/n) << '\n';
      }
      out.flush();
    }
  }
  return out.good() ? 0 : 1;
}
