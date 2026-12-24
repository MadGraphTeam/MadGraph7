// Interface to PYTHIA 8, compiled if DELTAR_PYTHIA8 is set.
// deltar_evolution: coupling and parton densities of the shower for the
// first emission of deltar_mode=3.
#include "Pythia8Plugins/DeltaRShower.h"
#include "Pythia8Plugins/DeltaREvolution.h"
#include <iomanip>
#include <iostream>
#include <memory>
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
      throw DeltaRShowerError("deltar_evolution needs global recoil and "
        "the default scales and parton densities (set 13) of the shower");
  }
};

thread_local std::unique_ptr<EvolutionProvider> evolution;
} // namespace

// heavy: masses of c and b. scales: pT0 and lower cutoff of the ISR, lower
// cutoff of the FSR, scales of the forced c and b branchings, all in GeV.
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
    std::cerr << "deltar_evolution, initialisation: " << e.what() << '\n';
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

// Parton density f (not x f) for a PDG id.
extern "C" int mg7_deltar_pdf_v1(int beam, int id, double x, double q,
    double* value) {
  try {
    if (!evolution || !value) return 1;
    *value = evolution->inputs.xf(beam, id, x, q) / x;
    return !std::isfinite(*value);
  } catch (const std::exception& e) {
    std::cerr << "deltar_evolution, parton density: " << e.what() << '\n';
    return 1;
  }
}
