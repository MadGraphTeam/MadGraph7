// Validate the inputs of a first-emission calculation without a shower draw.
#include "Pythia8Plugins/DeltaRShower.h"
#include "Pythia8Plugins/DeltaREvolution.h"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace Pythia8;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

template<class F> void invalid(F&& query) {
  try {
    query();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid query accepted");
}

std::string dataPath() {
  const char* dir = std::getenv("PYTHIA8DATA");
  if (!dir || !*dir) throw std::runtime_error("set PYTHIA8DATA");
  return std::string(dir) + "/../pdfdata/";
}

void checkPDF(DeltaREvolution& source, std::string setA, std::string setB) {
  LHAGrid1 a(2212, setA, dataPath());
  LHAGrid1 b(2212, setB, dataPath());
  require(a.isSetup() && b.isSetup(), "could not open reference grids");
  int changes = 0, checked = 0;
  for (int id : {21, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5}) {
    for (double x : {1e-6, 2e-4, .08, .4, .981}) {
      for (double q : {1., 1.49, 1.51, 2., 4.79, 4.81, 10., 87., 1500.}) {
        const double v = source.xf(1, id, x, q);
        const double w = source.xf(2, id, x, q);
        require(v == a.xf(id, x, q*q), "beam A");
        require(w == b.xf(id, x, q*q), "beam B");
        checked += 2;
        changes += (v != w);
      }
    }
  }
  require((changes > 0) == (setA != setB), "PDF substitution control failed");
  std::cout << "Checked " << checked << " PDF queries (sets " << setA << ", "
            << setB << "), differing beam values " << changes << '\n';
  invalid([&]() { source.xf(0, 21, .1, 1.); });
  invalid([&]() { source.xf(1, 6, .1, 1.); });
  invalid([&]() { source.xf(1, 2, .0, 1.); });
  invalid([&]() { source.xf(2, 2, .1, 0.); });
  invalid([&]() { source.xf(1, 21, .1, std::numeric_limits<double>::infinity()); });
}

void checkInstalled() {
  DeltaRShower shower(6500., 6500., 0);
  auto& py = shower.pythiaObject();
  DeltaREvolution inputs(py);
  const int seed = 147507;
  py.rndm.init(seed);
  double reference = py.rndm.flat();
  py.rndm.init(seed);
  checkPDF(inputs, "13", "13");
  std::ostringstream before, after;
  deltaRProfile(py).write(before);
  inputs.profile.write(after);
  require(before.str() == after.str(), "profile mismatch");
  require(py.rndm.flat() == reference, "consumed a shower random number");
}

void checkInjected() {
  Pythia py(dataPath() + "../xmldoc", false);
  invalid([&]() { DeltaREvolution invalidBeforeInit(py); });
  // The setting word remains 13 on both sides. The second beam must
  // use the supplied set 15 instead of a new PDF read from the settings.
  for (const char* line : {"Print:quiet = on", "PDF:pSet = 13",
         "HardQCD:all = on", "PhaseSpace:pTHatMin = 20",
         "PartonLevel:MPI = off", "HadronLevel:all = off"})
    require(py.readString(line), "invalid setting");
  auto a = std::make_shared<LHAGrid1>(2212, "13", dataPath());
  auto b = std::make_shared<LHAGrid1>(2212, "15", dataPath());
  require(py.setPDFPtr(a,b), "PDF injection failed");
  require(py.init(), "initialisation failed");
  DeltaREvolution inputs(py);
  require(inputs.profile.pdfSetA == "13" && inputs.profile.pdfSetB == "13",
          "setting word is not the intended negative control");
  checkPDF(inputs, "13", "15");
}
} // namespace

int main() {
  try {
    checkInstalled();
    checkInjected();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
