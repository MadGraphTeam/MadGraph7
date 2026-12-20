// Optional validation-only observer for the fixed-n W+ FxFx/Delta test.
// Compiled into the standard driver. No change to matching decisions.
#ifndef MG5_FXFX_OBSERVER_H
#define MG5_FXFX_OBSERVER_H
#include "fxfx_delta.h"
#include "fjcore.hh"
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>

namespace mg5fxfx {
class ObserverHook : public DeltaMatching {
public:
  explicit ObserverHook(Pythia8::Pythia& generator)
      : DeltaMatching([this](const Trial& t, Outcome x) { save(t, x); }), py(generator) {}

  bool initAfterBeams() override {
    if (!DeltaMatching::initAfterBeams()) return false;
    auto& s = *settingsPtr;
    if (s.word("Main:spareWord1") != "average")
      throw Error("the observer expects event_norm = average");
    for (const auto key : {"PartonLevel:MPI", "HadronLevel:all", "BeamRemnants:primordialKT",
         "TimeShower:QEDshowerByQ", "TimeShower:QEDshowerByL", "TimeShower:QEDshowerByOther",
         "TimeShower:QEDshowerByGamma", "SpaceShower:QEDshowerByQ", "SpaceShower:QEDshowerByL",
         "TimeShower:MEcorrections", "SpaceShower:MEcorrections"})
      if (s.flag(key)) throw Error(std::string("observer requires off for ") + key);
    total = s.mode("Main:spareMode1");
    const char* path = std::getenv("MG5_FXFX_CSV");
    if (!path || !path[0] || std::ifstream(path).good())
      throw Error("set MG5_FXFX_CSV to a fresh output path");
    out.open(path);
    if (!out) throw Error("could not create observer output");
    // Optional paired test on the same shower, including vetoed events.
    // Save only weak-tagged inputs. Others have identical matching problems.
    const char* paired = std::getenv("MG5_FXFX_WEAK_CSV");
    if (paired && paired[0]) {
      if (s.flag("MG7:matchWeakJets") || std::ifstream(paired).good())
        throw Error("weak comparison requires native matching and a fresh file");
      shadow.open(paired);
      if (!shadow) throw Error("could not create weak comparison");
      shadow << std::setprecision(17)
             << "index,nweak,native_veto,matched_veto,w_pt,w_y,nj,nj30,nj50,"
             << "j1_pt,j2_pt,j3_pt,sqrt_d01,sqrt_d12,sqrt_d23\n";
    }
    out << std::setprecision(17)
        << "index,npNLO,kind,nlight,nweak,qcut,njetmax,scalup,w_lhe,outcome,w_accepted"
        << ",try,n_isr,n_fsr,n_other,n_global,n_forced,ptmax,n_above"
        << ",match01,match12,match23,w_pt,w_y,nj,nj30,nj50,j1_pt,j2_pt,j3_pt"
        << ",sqrt_d01,sqrt_d12,sqrt_d23\n";
    return true;
  }

  // Observation only. An internal retry restarts the emission ledger.
  bool canVetoISREmission() override { return true; }
  bool doVetoISREmission(int sizeOld, const Pythia8::Event& event, int system) override {
    sync();
    if (system != 0) { ++em.other; return false; }
    ++em.isr;
    const double t = emission();
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() != -41 || event[i].id() != 21) continue;
      const int daughter = event[i].daughter2();
      if (daughter <= 0 || daughter >= event.size()) continue;
      const int id = event[daughter].idAbs();
      if (id != 4 && id != 5) continue;
      const double m = std::max(id == 4 ? 1.2 : 4., particleDataPtr->m0(id));
      if (t * t <= 2. * m * m * (1. + 1.e-9)) ++em.forced;
    }
    return false;
  }

  bool canVetoFSREmission() override { return true; }
  bool doVetoFSREmission(int sizeOld, const Pythia8::Event& event, int system,
                         bool resonance) override {
    sync();
    if (system != 0 || resonance) { ++em.other; return false; }
    ++em.fsr;
    emission();
    // Same recoil diagnostic as shower.cc. Multiple status-52 particles,
    // or a lone non-colour partner, indicate global recoil.
    int rad = 0, rec = 0, nRec = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (!rad && event[i].status() == 51) rad = event[i].mother1();
      if (event[i].status() == 52) { ++nRec; rec = event[i].mother1(); }
    }
    if (nRec >= 2) ++em.global;
    else if (nRec == 1 && rad > 0 && rec > 0) {
      const auto& a = event[rad];
      const auto& b = event[rec];
      if (!(a.col() && a.col() == b.acol()) && !(a.acol() && a.acol() == b.col()))
        ++em.global;
    }
    return false;
  }

  bool doVetoPartonLevelEarly(const Pythia8::Event& event) override {
    sync();
    if (!shadow.is_open() || !current().weak)
      return DeltaMatching::doVetoPartonLevelEarly(event);
    // In the supported fixed-n samples the process cut is unchanged:
    // n < nMax implies nLight <= n + 1 <= nMax. The parton veto
    // sorts eventProcessOrig afresh. Restore it before the actual veto.
    const auto original = eventProcessOrig;
    for (auto& p : eventProcessOrig)
      if (p.isFinal() && p.colType() != 0) p.scale(current().scale);
    const bool matched = JetMatchingMadgraph::doVetoPartonLevelEarly(event);
    if (!typeSet[2].empty() || int(typeSet[0].size()) != current().light)
      throw Error("wrong alternative matching subset");
    eventProcessOrig = original;
    const bool native = DeltaMatching::doVetoPartonLevelEarly(event);
    shadow << current().index << ',' << current().weak << ',' << int(native)
           << ',' << int(matched);
    physical(event, shadow);
    shadow << '\n';
    if (!shadow) throw Error("could not write weak comparison");
    return native;
  }

private:
  Pythia8::Pythia& py;
  std::ofstream out, shadow;
  long total = 0, rows = 0;
  struct Emissions {
    long index = 0;
    int attempt = -1, isr = 0, fsr = 0, other = 0, global = 0, forced = 0, above = 0;
    double max = 0.;
  } em;

  void sync() {
    const int attempt = infoPtr->getCounter(14);
    if (current().index == em.index && attempt == em.attempt) return;
    em = Emissions{};
    em.index = current().index;
    em.attempt = attempt;
  }

  double emission() {
    const double t = infoPtr->pTnow();
    if (!std::isfinite(t) || t < 0.) throw Error("invalid evolution scale");
    em.max = std::max(em.max, t);
    if (t > current().scale * (1. + 1.e-7)) ++em.above;
    return t;
  }

  void save(const Trial& t, Outcome status) {
    if (++rows != t.index) throw Error("missing or repeated LHE index");
    const bool ok = status == Outcome::accepted;
    const char* what = ok ? "accepted" : status == Outcome::partonVeto ? "parton_veto"
        : status == Outcome::processVeto ? "process_veto" : "lost";
    const double w = ok ? py.info.weight() : 0.;
    if (ok && (!std::isfinite(w) || std::abs(w - t.weight) > 1.e-10 * std::abs(t.weight)))
      throw Error("accepted Pythia weight differs from XWGTUP");
    if (em.index != t.index) em = Emissions{};
    out << t.index << ',' << t.born << ',' << (t.kind == '0' ? "S0" : std::string(1, t.kind))
        << ',' << t.light << ',' << t.weak << ',' << settingsPtr->parm("JetMatching:qCut")
        << ',' << settingsPtr->mode("JetMatching:nJetMax") << ',' << t.scale << ',' << t.weight
        << ',' << what << ',' << w << ',' << em.attempt << ',' << em.isr << ',' << em.fsr
        << ',' << em.other << ',' << em.global << ',' << em.forced << ',' << em.max << ',' << em.above;
    for (size_t i = 0; i < 3; ++i) {
      if (i < t.filteredDJR.size()) out << ',' << t.filteredDJR[i];
      else out << ",nan";
    }
    if (ok) physical(py.event, out);
    else out << ",nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan";
    out << '\n';
    if (rows == total || rows % 4096 == 0) out.flush();
    if (!out) throw Error("could not write observer output");
  }

  void physical(const Pythia8::Event& event, std::ostream& output) {
    int iw = -1;
    std::vector<fjcore::PseudoJet> input;
    for (int i = 1; i < event.size(); ++i) {
      const auto& p = event[i];
      if (!p.isFinal()) continue;
      if (p.id() == 24) {
        if (iw >= 0) throw Error("multiple stable W+ particles");
        iw = i;
      }
      if ((p.idAbs() >= 1 && p.idAbs() <= 5) || p.id() == 21)
        input.emplace_back(p.px(), p.py(), p.pz(), p.e());
    }
    if (iw < 0) throw Error("missing stable W+");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 3> pts = {nan, nan, nan}, d = {nan, nan, nan};
    int n = 0, n30 = 0, n50 = 0;
    if (!input.empty()) {
      fjcore::ClusterSequence jets(input, fjcore::JetDefinition(fjcore::antikt_algorithm, .4));
      for (const auto& j : fjcore::sorted_by_pt(jets.inclusive_jets(20.))) {
        if (!(j.pt() > 20. && std::abs(j.eta()) < 4.5)) continue;
        if (n < 3) pts[n] = j.pt();
        ++n;
        n30 += int(j.pt() > 30.);
        n50 += int(j.pt() > 50.);
      }
      fjcore::ClusterSequence kt(input, fjcore::JetDefinition(fjcore::kt_algorithm, 1.));
      for (size_t i = 0; i < d.size() && i < input.size(); ++i)
        d[i] = std::sqrt(std::max(0., kt.exclusive_dmerge(i)));
    }
    output << ',' << event[iw].pT() << ',' << event[iw].y() << ',' << n << ',' << n30 << ',' << n50;
    for (const double pt : pts) output << ',' << pt;
    for (const double q : d) output << ',' << q;
  }
};
} // namespace mg5fxfx
#endif
