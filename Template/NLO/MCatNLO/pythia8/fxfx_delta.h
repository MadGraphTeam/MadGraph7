// FxFx matching for direct, fixed-multiplicity MC@NLO-Delta records.
// The LHE pt_clust_i flags describe the matching problem. Only scalup_i_j
// supplies radiation starts. Keep both on the same event throughout next().
#ifndef MG5_FXFX_DELTA_H
#define MG5_FXFX_DELTA_H

#include "Pythia8/Pythia.h"
#include <stdexcept>

namespace mg5fxfx {
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
}

#if PYTHIA_VERSION_INTEGER >= 8318
#include "Pythia8Plugins/JetMatchingHooks.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace mg5fxfx {

// FxFx merging that matches every light parton of the hard process to a jet,
// also those from weak clusterings, and that clusters the light partons
// radiated by top quarks with the other light partons (option
// MG7:matchWeakJets for events generated without fxfx_delta).
class LightMatching : public Pythia8::JetMatchingMadgraph {
public:
  bool doVetoProcessLevel(Pythia8::Event& process) override {
    // Pythia recognises partons from weak clusterings by a scale below
    // SCALUP. Set all scales to SCALUP in a copy, so that the starts of the
    // shower do not change.
    Pythia8::Event copy = process;
    for (int i = 0; i < copy.size(); ++i)
      if (copy[i].isFinal() && (copy[i].isGluon() || copy[i].idAbs() <= 5))
        copy[i].scale(infoPtr->scalup());
    return JetMatchingMadgraph::doVetoProcessLevel(copy);
  }

  // Light partons radiated by the top quarks enter the clustering of the
  // light jets, like the same partons in the matrix elements. Pythia would
  // use another measure for them, and the multiplicities would overlap.
  void jetAlgorithmInput(const Pythia8::Event& event, int type) override {
    JetMatchingMadgraph::jetAlgorithmInput(event, type);
    if (typeSet[1].empty() || type != 0) return;
    for (int i = 0; i < workEventJet.size(); ++i) {
      auto& p = workEventJet[i];
      if (p.status() >= 0 || !workEvent[i].isFinal()
          || !(p.isGluon() || p.idAbs() <= 5)) continue;
      // The first ancestor among the hard partons decides, as in Pythia
      for (int k = p.daughter1(); k > 0; k = event[k].mother1()) {
        if (typeSet[2].count(k)) break;
        if (typeSet[1].count(k)) { p.statusPos(); break; }
      }
    }
  }

  int matchPartonsToJetsHeavy() override {
    return typeSet[1].empty() ? JetMatchingMadgraph::matchPartonsToJetsHeavy() : 0;
  }
};

class DeltaMatching : public LightMatching {
public:
  enum class Outcome { accepted, processVeto, partonVeto, lost };
  struct Trial {
    long index = 0;              // one-based LHE input index
    int born = 0, light = 0, weak = 0; // weak always counts original LHE labels
    char kind = '?';             // S/H, or 0/W/F for Delta-r
    double weight = 0., scale = 0.;
    std::vector<double> filteredDJR; // sqrt(dij) for the matching subset only
  };
  using Observer = std::function<void(const Trial&, Outcome)>;

  explicit DeltaMatching(Observer observer = {}) : observe(observer) {}

  bool initAfterBeams() override {
    auto& s = *settingsPtr;
    // The shower counts every outgoing coloured Born particle, while
    // npNLO and the merging veto count only light partons.  In the two
    // supported families the settings disambiguate these counts. Check
    // the corresponding particle content on *each* record below.
    const int nColoured = s.mode("TimeShower:nPartonsInBorn");
    const int nMax = s.mode("JetMatching:nJetMax");
    nHeavy = (nMax == 1 && nColoured >= 2) ? 2 : 0;
    nBorn = nColoured - nHeavy;
    mode = s.mode("Main:spareMode2");
    matchWeakJets = s.isFlag("MG7:matchWeakJets") && s.flag("MG7:matchWeakJets");
    if (nBorn < 0 || nMax < nBorn
        || (mode != 0 && mode != 3)
        || s.flag("TimeShower:globalRecoil") != (mode != 3 || nColoured != 0)
        || s.mode("TimeShower:globalRecoilMode") != 2
        || s.mode("PartonShowers:model") != 1 || !s.flag("PartonLevel:all")
        || !s.flag("Beams:setDipoleShowerStartingScalesFromLHEF")
        || !s.flag("Beams:setProductionScalesFromLHEF")
        || !s.flag("JetMatching:doFxFx") || !s.flag("JetMatching:merge")
        || !s.flag("JetMatching:doVeto") || s.flag("JetMatching:doShowerKt")
        || s.flag("JetMatching:setMad") || s.mode("JetMatching:scheme") != 1
        || s.mode("JetMatching:nQmatch") != 5
        || s.mode("JetMatching:exclusive") != 2
        || s.flag("ProcessLevel:resonanceDecays")
        || !(s.parm("JetMatching:qCutME") > 0.)
        || !std::isfinite(s.parm("JetMatching:qCut"))
        || !(s.parm("JetMatching:qCut") > s.parm("JetMatching:qCutME")))
      throw Error("inconsistent FxFx/Delta shower settings");
    return JetMatchingMadgraph::initAfterBeams();
  }

  // Call immediately after LHAupLHEF::setEvent, before ProcessContainer
  // copies the scales. Pythia 8.318 includes *all* attributes ending in
  // _i in the leg minima. That includes the weak-jet tag, 1 MeV below
  // SCALUP. The original header and directed scales remain in Info.
  void read(const Pythia8::Info& info, std::vector<Pythia8::LHAParticle>& part,
            double& scale, double weight) {
    if (pending) finish(Outcome::lost);
    trial = Trial{};
    trial.index = ++nRead;
    trial.born = nBorn;
    trial.weight = weight;
    trial.scale = info.getScalesAttribute("SCALUP");
    if (info.LHEFversion() != 3 || !info.scales || !std::isfinite(weight)
        || !(trial.scale > 0.001) || !std::isfinite(trial.scale))
      fail("invalid LHEF3 scales, SCALUP or weight");
    if (info.getEventAttribute("npNLO", true) != std::to_string(nBorn)
        || info.getEventAttribute("npLO", true) != "-1")
      fail("npNLO/npLO disagree with the fixed Born multiplicity");
    trial.kind = kind(info.getEventComments());
    const int count = int(part.size());
    if (count < 4) fail("missing LHE particles");
    weak.assign(count, false);
    size_t fields = 0;
    int singlets = 0, tops = 0, antiTops = 0;
    double largest = 0.;
    for (int i = 1; i < count; ++i) {
      auto& p = part[i];
      const bool beam = i <= 2;
      if (p.statusPart != (beam ? -1 : 1) || p.mother1Part != (beam ? 0 : 1)
          || p.mother2Part != (beam ? 0 : 2))
        fail("expected two beams and direct final-state daughters");
      const int id = std::abs(p.idPart);
      const bool quark = id >= 1 && id <= 5;
      const bool light = quark || p.idPart == 21;
      const int c = p.col1Part, a = p.col2Part;
      const bool top = id == 6;
      if (top) {
        if (beam || !nHeavy || !(p.mPart > 0.) || !std::isfinite(p.mPart))
          fail("unexpected or massless top quark");
        if (p.idPart == 6) ++tops;
        else ++antiTops;
      }
      if (quark || top) {
        if (p.idPart > 0 ? c <= 0 || a != 0 : a <= 0 || c != 0)
          fail("invalid quark colours");
      } else if (light) {
        if (c <= 0 || a <= 0 || c == a) fail("invalid gluon colours");
      } else {
        if (beam || p.idPart != 24 || c || a) fail("expected direct W+");
        ++singlets;
      }
      for (const int line : {c, a}) {
        if (!line) continue;
        int occurrences = 0, flow = 0;
        for (int j = 1; j < count; ++j) {
          const int colour = int(part[j].col1Part == line);
          const int anti = int(part[j].col2Part == line);
          occurrences += colour + anti;
          flow += (j <= 2 ? -1 : 1) * (colour - anti);
        }
        if (occurrences != 2 || flow != 0) fail("broken hard colour line");
      }
      if (!beam) {
        const double tag = info.getScalesAttribute("pt_clust_" + std::to_string(i));
        ++fields;
        const double diff = trial.scale - tag;
        // ES24.16 relative to the serialized header scale. A W can
        // also carry the lower label but never counts as a weak jet.
        const bool lower = std::abs(diff - 0.001) <= 1.e-8;
        // A top has a directed shower scale and the lower clustering
        // tag. It remains a heavy hard leg in both matching options.
        if (top && !lower) fail("expected lower top clustering tag");
        // Only the matching copy sees this variation. Keep the input label
        // count for the observer and validate all original tags and starts.
        weak[i] = light && lower && !matchWeakJets;
        if (!std::isfinite(tag) || !(tag > 0.)
            || (!lower && std::abs(diff) > 1.e-8))
          fail("missing or ambiguous pt_clust_" + std::to_string(i));
        if (light) ++trial.light;
        if (light && lower) ++trial.weak;
      }
      p.scalePart = -1.;
      if (!light && !top) continue;
      for (int j = 1; j < count; ++j) {
        if (i == j || !connected(p, part[j])) continue;
        const std::string key = "scalup_" + std::to_string(i) + "_" + std::to_string(j);
        const double q = info.getScalesAttribute(key);
        ++fields;
        if (!(q > 0.) || !std::isfinite(q) || q > trial.scale
            || (mode == 3 && q != trial.scale))
          fail("invalid or missing directed scale " + key);
        if (p.scalePart < 0. || q < p.scalePart) p.scalePart = q;
        largest = std::max(largest, q);
      }
      if (p.scalePart < 0.) fail("coloured leg without a shower start");
    }
    if (fields != info.scales->attributes.size() || largest != trial.scale)
      fail("unexpected scale key or inconsistent maximum directed start");
    const bool real = trial.kind != 'S' && trial.kind != '0';
    if (singlets != (nHeavy ? 0 : 1) || tops != nHeavy / 2
        || antiTops != nHeavy / 2 || trial.light != nBorn + int(real))
      fail("inconsistent hard multiplicity and event class");
    scale = trial.scale;
    original = part;
    pending = true;
    sorted = false;
    checked = false;
  }

  bool doVetoProcessLevel(Pythia8::Event& process) override {
    if (!pending || sorted || process.size() != int(original.size()) + 2
        || infoPtr->scalup() != trial.scale || process.scale() != trial.scale)
      fail("inconsistent LHE to hard-process mapping");
    // JetMatching saves eventProcessOrig and reads its labels again at
    // parton level. Set the flags on a copy. Never alter the hard process
    // used for radiation, including a weak parton's physical start.
    Pythia8::Event copy = process;
    for (int i = 1; i < int(original.size()); ++i) {
      const auto& p = original[i];
      auto& c = copy[i + 2];
      if (c.id() != p.idPart || c.col() != p.col1Part || c.acol() != p.col2Part
          || (i > 2 && (!c.isFinal() || c.mother1() != 3 || c.mother2() != 4))
          || (p.scalePart > 0. && c.scale() != p.scalePart))
        fail("particle or shower start changed at LHE leg " + std::to_string(i));
      if (i > 2 && c.colType() != 0 && c.idAbs() != 6)
        c.scale(weak[i] ? (std::trunc(1000. * trial.scale) - 0.5) * 0.001
                        : trial.scale);
    }
    const bool veto = JetMatchingMadgraph::doVetoProcessLevel(copy);
    checkLabels();
    if (npNLO() != nBorn || getProcessSubset().size() != trial.light - excluded())
      fail("wrong Born multiplicity or process matching subset");
    sorted = true;
    if (veto) finish(Outcome::processVeto);
    return veto;
  }

  bool doVetoPartonLevelEarly(const Pythia8::Event& event) override {
    if (!pending || !sorted) fail("parton veto without a corresponding hard event");
    const bool veto = JetMatchingMadgraph::doVetoPartonLevelEarly(event);
    checkLabels();
    const auto counts = nMEpartons();
    if (counts.first != trial.light || counts.second != trial.light - excluded())
      fail("wrong matrix-element matching multiplicities");
    if (observe) trial.filteredDJR = getDJR();
    checked = true;
    if (veto) finish(Outcome::partonVeto);
    return veto;
  }

  // Call once after each next(), including the final false return. A
  // vetoed tail can exhaust the reader inside a single call.
  void result(bool accepted) {
    if (accepted && (!pending || !checked)) fail("event bypassed the FxFx veto");
    if (pending) finish(accepted ? Outcome::accepted : Outcome::lost);
  }

  const Trial& current() const { return trial; }
  long nRead = 0, nAccepted = 0, nProcessVeto = 0, nPartonVeto = 0, nLost = 0;

private:
  int nBorn = -1, nHeavy = 0, mode = -1;
  bool matchWeakJets = false;
  int excluded() const { return matchWeakJets ? 0 : trial.weak; }
  bool pending = false, sorted = false, checked = false;
  Trial trial;
  Observer observe;
  std::vector<Pythia8::LHAParticle> original;
  std::vector<bool> weak;

  [[noreturn]] void fail(const std::string& reason) const {
    throw Error("FxFx/Delta LHE event " + std::to_string(trial.index) + ": " + reason);
  }

  static bool connected(const Pythia8::LHAParticle& a, const Pythia8::LHAParticle& b) {
    return (a.col1Part && (a.col1Part == b.col1Part || a.col1Part == b.col2Part))
        || (a.col2Part && (a.col2Part == b.col1Part || a.col2Part == b.col2Part));
  }

  char kind(const std::string& comments) const {
    std::istringstream lines(comments);
    std::string line, word;
    char result = '?';
    while (std::getline(lines, line)) {
      std::istringstream in(line);
      if (!(in >> word) || word != "#aMCatNLO") continue;
      if (result != '?' || !(in >> word) || (word != "1" && word != "2"))
        fail("invalid #aMCatNLO record");
      const bool real = word == "2";
      result = real ? 'H' : 'S';
      while (in >> word) {
        if (word != "DR3") continue;
        int code;
        double ceiling;
        if (mode != 3 || !(in >> code >> ceiling) || (in >> word)
            || code < 0 || code > 2 || real != (code != 0)
            || !(std::abs(ceiling - trial.scale) <= 5.1e-8 * trial.scale))
          fail("invalid DR3 class or continuation ceiling");
        result = "0WF"[code];
      }
      if (mode == 3 && (result == 'H' || result == 'S')) fail("missing DR3 class");
    }
    if (result == '?') fail("missing #aMCatNLO record");
    return result;
  }

  void checkLabels() const {
    if (int(typeSet[0].size()) != trial.light - excluded()
        || int(typeSet[2].size()) != excluded() || int(typeSet[1].size()) != nHeavy)
      fail("wrong number of light, weak or heavy matching partons");
    for (int i = 3; i < int(original.size()); ++i) {
      const int type = std::abs(original[i].idPart) == 6 ? 1 : (weak[i] ? 2 : 0);
      if (original[i].scalePart > 0. && !typeSet[type].count(i + 2))
        fail("matching label changed at LHE leg " + std::to_string(i));
    }
  }

  void finish(Outcome result) {
    if (result == Outcome::processVeto) ++nProcessVeto;
    if (result == Outcome::partonVeto) ++nPartonVeto;
    if (result == Outcome::lost) ++nLost;
    if (result == Outcome::accepted) ++nAccepted;
    pending = false;
    if (observe) observe(trial, result);
  }
};

} // namespace mg5fxfx
#endif
#endif
