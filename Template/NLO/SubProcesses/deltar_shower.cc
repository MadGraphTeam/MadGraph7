// One process-local shower per beam and Born multiplicity. This adapter
// never receives event weights or FKS labels. The trial is auxiliary: only
// its first accepted QCD scale and a bound on forced emissions leave it.
#include "Pythia8Plugins/DeltaRShower.h"
#include <iostream>
#include <map>
#include <memory>
#include <tuple>

extern "C" int mg7_deltar_first_v2(int n, const int* ids, const int* colours,
    const double* p, const double* beams, double start, int ntrial,
    const int* seeds, double* pt, double* forcedPtMax) {
  using namespace Pythia8;
  try {
    if (n < 3 || ntrial < 1 || !ids || !colours || !p || !beams || !seeds
        || !pt || !forcedPtMax)
      throw DeltaRShowerError("Invalid trial arguments");
    std::vector<DeltaRLeg> legs;
    legs.reserve(n);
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
    *forcedPtMax = shower->forcedPtMax(ids[0], ids[1]);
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

// The local first-emission law may borrow the shower coupling and/or
// the scale evolution of the incoming PDFs. Keep this instance separate
// from all first-emission trials. It never receives an event or a seed.
#if __has_include("Pythia8Plugins/DeltaREvolution.h")
#include "Pythia8Plugins/DeltaREvolution.h"
#include <iomanip>
#include <sstream>

namespace {
using namespace Pythia8;
struct EvolutionProvider {
  DeltaRShower shower;
  DeltaREvolution inputs;

  static std::string mass(int id, double value) {
    std::ostringstream s;
    s << id << ":m0 = " << std::setprecision(17) << value;
    return s.str();
  }
  EvolutionProvider(const double* beams, const double* heavy)
    : shower(beams[0], beams[1], 0, {mass(4, heavy[0]), mass(5, heavy[1])}),
      inputs(shower.pythiaObject()) {
    const auto& p = inputs.profile;
    if (p.isrDipoleRecoil || p.isrFactorMultFac != 1. || p.isrUseFixedFacScale
        || p.isrPdfMode != 0 || p.fsrWeightGluonToQuark > 4 ||
        p.pdfSetA != "13" || p.pdfSetB != "13")
      throw DeltaRShowerError("unsupported nominal first-emission inputs");
  }
};

thread_local std::unique_ptr<EvolutionProvider> evolution;
} // namespace

// All dimensional arguments here are in GeV. Scales are the effective
// smooth ISR scale, hard ISR floor, hard FSR floor, and heavy thresholds.
extern "C" int mg7_deltar_init_inputs_v1(const double* beams,
    const double* heavy, double* scales) {
  try {
    evolution.reset();
    if (!beams || !heavy || !scales) return 1;
    evolution.reset(new EvolutionProvider(beams, heavy));
    const auto& p = evolution->inputs.profile;
    scales[0] = p.isrPT0;
    scales[1] = p.isrPTmin;
    scales[2] = p.fsrPTmin;
    scales[3] = p.forcedCharm;
    scales[4] = p.forcedBottom;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "DeltaR evolution initialization: " << e.what() << '\n';
    return 1;
  }
}

extern "C" int mg7_deltar_alpha_v1(int isISR, double q, double* value) {
  try {
    if (!evolution || !value || !(q > 0.) || !std::isfinite(q)) return 1;
    const auto& p = evolution->inputs.profile;
    *value = isISR ? p.isrAlphaS(q) : p.fsrAlphaS(q);
    return !std::isfinite(*value) || *value <= 0.;
  } catch (...) { return 1; }
}

// Return f, in the same convention as pdg2pdf. Flavours use PDG ids.
extern "C" int mg7_deltar_pdf_v1(int beam, int id, double x, double q,
    double* value) {
  try {
    if (!evolution || !value) return 1;
    *value = evolution->inputs.xf(beam, id, x, q) / x;
    return !std::isfinite(*value);
  } catch (const std::exception& e) {
    std::cerr << "DeltaR PDF query: " << e.what() << '\n';
    return 1;
  }
}
#else
// An earlier installation can still serve the auxiliary trials.
extern "C" int mg7_deltar_init_inputs_v1(const double*, const double*, double*) { return -1; }
extern "C" int mg7_deltar_alpha_v1(int, double, double*) { return -1; }
extern "C" int mg7_deltar_pdf_v1(int, int, double, double, double*) { return -1; }
#endif
