// Frozen PDF factors for the moving endpoint of an ISR splitting integral.
// Pure quadrature, independent of the shower trial and veto algorithms.
#include "Pythia8/PartonDistributions.h"
#include <cmath>
#include <string>

extern "C" int edgePDF(const char *dir, int n, int m, const int *flavour,
                       const double *x, const double *z, double *ratio) {
  Pythia8::LHAGrid1 pdf(2212, "15", std::string(dir));
  if (!pdf.isSetup()) return 1;
  const double q2 = 100. * 100.;
  for (int i = 0; i < n; ++i) {
    const int id = flavour[i];
    if (!(x[i] > 0. && x[i] < 1.) ||
        (id != 21 && (!id || std::abs(id) > 3))) return 2;
    const double den = pdf.xf(id, x[i], q2);
    if (!std::isfinite(den)) return 3;
    if (!(den > 0.)) {
      // A shower row with a vanishing external PDF is outside the
      // analytic ratio test. Signal it and keep it in the survival scan.
      for (int j = 0; j < m; ++j)
        ratio[2*(m*i+j)] = ratio[2*(m*i+j)+1] = NAN;
      continue;
    }
    for (int j = 0; j < m; ++j) {
      if (!(z[j] > 0. && z[j] < 1.)) return 4;
      const double y = x[i]/z[j];
      double same = 0., other = 0.;
      if (y < 1.) {
        same = pdf.xf(id, y, q2);
        if (id == 21) {
          for (int q = 1; q <= 5; ++q)
            other += pdf.xf(q, y, q2) + pdf.xf(-q, y, q2);
        } else {
          other = pdf.xf(21, y, q2);
        }
      }
      if (!std::isfinite(same + other)) return 5;
      ratio[2*(m*i+j)] = same/den;
      ratio[2*(m*i+j)+1] = other/den;
    }
  }
  return 0;
}
