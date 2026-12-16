// One process-local shower per beam and Born multiplicity. This adapter
// never receives event weights or FKS labels. The trial is auxiliary: only
// its first accepted QCD scale leaves the shower.
#include "Pythia8Plugins/DeltaRShower.h"
#include <iostream>
#include <map>
#include <memory>
#include <tuple>

extern "C" int mg7_deltar_first(int n, const int* ids, const int* colours,
    const double* p, const double* beams, double start, int ntrial,
    const int* seeds, double* pt) {
  using namespace Pythia8;
  try {
    std::vector<DeltaRLeg> legs;
    int ncol = 0;
    for (int i=0; i<n; ++i) {
      legs.push_back({ids[i], colours[2*i], colours[2*i+1],
        p[4*i], p[4*i+1], p[4*i+2], p[4*i+3]});
      if (i >= 2 && (colours[2*i] || colours[2*i+1])) ++ncol;
    }
    using Key = std::tuple<double,double,int>;
    static thread_local std::map<Key,std::unique_ptr<DeltaRShower>> showers;
    auto& shower = showers[Key(beams[0],beams[1],ncol)];
    if (!shower) shower.reset(new DeltaRShower(beams[0],beams[1],ncol));
    for (int k=0; k<ntrial; ++k)
      pt[k] = shower->first(legs, start, seeds[k]).pt;
    return 0;
  } catch (const DeltaRShowerRetry&) {
    // No conditioning on a successful retry. Decline the whole row.
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "DeltaR first-emission trial failed: " << e.what() << '\n';
    return 1;
  }
}

extern "C" int mg7_deltar_available() { return 1; }
