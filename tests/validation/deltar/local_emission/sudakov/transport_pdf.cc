// Validation-only access to the same positive proton PDFs as Pythia's ISR.
// One set per serial MINT process. No Pythia event or random-number draw.
#include "Pythia8/PartonDistributions.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void fail(const char *message) {
  std::cerr << "Delta-r transport check: " << message << '\n';
  std::abort();
}

std::string path() {
  auto dir = std::getenv("DR_PDFDATA");
  if (!dir || !*dir) fail("set DR_PDFDATA to the Pythia PDF directory");
  return std::string(dir);
}
}

extern "C" double drpdf_(const int *set, const int *id,
                         const double *x, const double *q) {
  static Pythia8::LHAGrid1 lo(2212, "13", path());
  static Pythia8::LHAGrid1 nlo(2212, "15", path());
  if (!lo.isSetup() || !nlo.isSetup()) fail("missing shower PDF data");
  if ((*set != 13 && *set != 15) || !(*x > 0. && *x <= 1. && *q > 0.))
    fail("invalid scale, fraction or PDF");
  auto &pdf = (*set == 13 ? lo : nlo);
  // The native hard-code interface returns f, whereas the shower returns xf.
  double f = pdf.xf(*id == 0 ? 21 : *id, *x, (*q)*(*q)) / *x;
  if (!std::isfinite(f)) fail("invalid density");
  return f;
}
