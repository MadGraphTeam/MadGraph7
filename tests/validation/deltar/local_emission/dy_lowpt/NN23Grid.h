#pragma once
#include "Pythia8/PartonDistributions.h"
#include <memory>
#include <stdexcept>
#include <cmath>
extern "C" void nn23mc_all(double x, double q2, double *xf);
// One process, one thread. NN23 grids share the original Fortran COMMON block.
class NN23Grid final : public Pythia8::PDF {
public:
  NN23Grid() : Pythia8::PDF(2212) {
    // Preserve the separately interpolated signed flavours of the input grid.
    sSymmetric(false); cSymmetric(false); bSymmetric(false);
  }
  unsigned long long queries=0;
protected:
  void xfUpdate(int, double x, double q2) override {
    if (!(std::isfinite(x) && std::isfinite(q2)))
      throw std::runtime_error("NN23Grid received a nonfinite query");
    double tab[14];
    nn23mc_all(x,q2,tab);
    auto f=tab+6;
    xg=f[0]; xd=f[1]; xu=f[2]; xs=f[3]; xc=f[4]; xb=f[5];
    xdbar=f[-1]; xubar=f[-2]; xsbar=f[-3]; xcbar=f[-4]; xbbar=f[-5];
    xlepton=0.; xgamma=f[7];
    idSav=9;
    ++queries;
  }
};

struct NN23Beams {
  std::shared_ptr<NN23Grid> a = std::make_shared<NN23Grid>();
  std::shared_ptr<NN23Grid> b = std::make_shared<NN23Grid>();

  template<class Generator> void install(Generator& py) {
    if (!py.setPDFPtr(a,b)) throw std::runtime_error("Cannot set both beam PDFs");
  }
};

template<class Generator> void checkNN23(Generator& py) {
  auto a = py.beamA, b = py.beamB;
  constexpr double x = .00026826957952797245;
  constexpr double g = .2522400645836371;
  if (!(std::abs(a.xf(21,x,1.)-g)<1.e-12 && std::abs(b.xf(21,x,1.)-g)<1.e-12))
    throw std::runtime_error("wrong small-x gluon in initialized beam");
}
