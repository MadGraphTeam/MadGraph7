// FxFx merging of MC@NLO-Delta and MC@NLO-rho events (fxfx_delta) with a
// fixed number of Born jets. The attributes pt_clust_i of the event file
// tell which partons need a matched jet, and scalup_i_j are the starting
// scales of the shower. Pythia has one scale per parton for both, so that
// this class gives each step the right one.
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
  bool initAfterBeams() override {
    auto& s = *settingsPtr;
    // The shower counts all coloured Born partons, npNLO and the merging
    // only the light ones. Top pairs are merged up to one jet, W+ up to
    // two, which tells the two processes apart. read() checks each event.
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
      throw Error("the shower settings do not fit events generated with fxfx_delta");
    return JetMatchingMadgraph::initAfterBeams();
  }

  // Check an event and set the shower start of each parton to the smallest
  // scalup_i_j. Pythia also takes pt_clust_i into this minimum. Call it
  // right after LHAupLHEF::setEvent.
  void read(const Pythia8::Info& info, std::vector<Pythia8::LHAParticle>& part,
            double& scale, double weight) {
    if (pending) finish(Outcome::lost);
    ++nRead;
    nLight = nWeak = 0;
    scalup = info.getScalesAttribute("SCALUP");
    if (info.LHEFversion() != 3 || !info.scales || !std::isfinite(weight)
        || !(scalup > 0.001) || !std::isfinite(scalup))
      fail("invalid scales, SCALUP or weight");
    if (info.getEventAttribute("npNLO", true) != std::to_string(nBorn)
        || info.getEventAttribute("npLO", true) != "-1")
      fail("npNLO is not the Born multiplicity of the settings");
    const bool real = isReal(info.getEventComments());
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
        fail("expected two beams and stable final-state particles");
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
        if (beam || p.idPart != 24 || c || a) fail("expected a stable W+");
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
        if (occurrences != 2 || flow != 0) fail("broken colour line");
      }
      if (!beam) {
        const double tag = info.getScalesAttribute("pt_clust_" + std::to_string(i));
        ++fields;
        const double diff = scalup - tag;
        // SCALUP for a parton that needs a matched jet, 1 MeV less for
        // partons from weak clusterings and for heavy particles
        const bool lower = std::abs(diff - 0.001) <= 1.e-8;
        if (top && !lower) fail("a top quark cannot be matched to a jet");
        weak[i] = light && lower && !matchWeakJets;
        if (!std::isfinite(tag) || !(tag > 0.)
            || (!lower && std::abs(diff) > 1.e-8))
          fail("missing or ambiguous pt_clust_" + std::to_string(i));
        if (light) ++nLight;
        if (weak[i]) ++nWeak;
      }
      p.scalePart = -1.;
      if (!light && !top) continue;
      for (int j = 1; j < count; ++j) {
        if (i == j || !connected(p, part[j])) continue;
        const std::string key = "scalup_" + std::to_string(i) + "_" + std::to_string(j);
        const double q = info.getScalesAttribute(key);
        ++fields;
        if (!(q > 0.) || !std::isfinite(q) || q > scalup
            || (mode == 3 && q != scalup))
          fail("invalid or missing " + key);
        if (p.scalePart < 0. || q < p.scalePart) p.scalePart = q;
        largest = std::max(largest, q);
      }
      if (p.scalePart < 0.) fail("coloured parton without a shower start");
    }
    if (fields != info.scales->attributes.size() || largest != scalup)
      fail("unexpected scale, or SCALUP is not the largest scalup_i_j");
    if (singlets != (nHeavy ? 0 : 1) || tops != nHeavy / 2
        || antiTops != nHeavy / 2 || nLight != nBorn + int(real))
      fail("the particles do not fit npNLO and the S/H label");
    scale = scalup;
    original = part;
    pending = true;
    sorted = false;
    checked = false;
  }

  bool doVetoProcessLevel(Pythia8::Event& process) override {
    if (!pending || sorted || process.size() != int(original.size()) + 2
        || infoPtr->scalup() != scalup || process.scale() != scalup)
      fail("the hard process is not that of the event file");
    // Pythia recognises partons from weak clusterings by their scale. Set
    // it in a copy, so that the starts of the shower do not change.
    Pythia8::Event copy = process;
    for (int i = 1; i < int(original.size()); ++i) {
      const auto& p = original[i];
      auto& c = copy[i + 2];
      if (c.id() != p.idPart || c.col() != p.col1Part || c.acol() != p.col2Part
          || (i > 2 && (!c.isFinal() || c.mother1() != 3 || c.mother2() != 4))
          || (p.scalePart > 0. && c.scale() != p.scalePart))
        fail("the shower changed particle " + std::to_string(i));
      if (i > 2 && c.colType() != 0 && c.idAbs() != 6)
        c.scale(weak[i] ? (std::trunc(1000. * scalup) - 0.5) * 0.001 : scalup);
    }
    const bool veto = JetMatchingMadgraph::doVetoProcessLevel(copy);
    checkLabels();
    if (npNLO() != nBorn || getProcessSubset().size() != nLight - nWeak)
      fail("wrong number of partons to be matched");
    sorted = true;
    if (veto) finish(Outcome::processVeto);
    return veto;
  }

  bool doVetoPartonLevelEarly(const Pythia8::Event& event) override {
    if (!pending || !sorted) fail("no hard event for the veto");
    const bool veto = JetMatchingMadgraph::doVetoPartonLevelEarly(event);
    checkLabels();
    const auto counts = nMEpartons();
    if (counts.first != nLight || counts.second != nLight - nWeak)
      fail("wrong number of partons in the veto");
    checked = true;
    if (veto) finish(Outcome::partonVeto);
    return veto;
  }

  // Call once after each next(), also after the last one, which returns
  // false. A single call can read several vetoed events.
  void result(bool accepted) {
    if (accepted && (!pending || !checked)) fail("the event was not tested by the veto");
    if (pending) finish(accepted ? Outcome::accepted : Outcome::lost);
  }

  long nRead = 0, nAccepted = 0, nProcessVeto = 0, nPartonVeto = 0, nLost = 0;

private:
  enum class Outcome { accepted, processVeto, partonVeto, lost };
  int nBorn = -1, nHeavy = 0, mode = -1;
  bool matchWeakJets = false;
  bool pending = false, sorted = false, checked = false;
  // The current event: light partons, those not matched to jets, SCALUP
  int nLight = 0, nWeak = 0;
  double scalup = 0.;
  std::vector<Pythia8::LHAParticle> original;
  std::vector<bool> weak;

  [[noreturn]] void fail(const std::string& reason) const {
    throw Error("event " + std::to_string(nRead) + " of fxfx_delta: " + reason);
  }

  static bool connected(const Pythia8::LHAParticle& a, const Pythia8::LHAParticle& b) {
    return (a.col1Part && (a.col1Part == b.col1Part || a.col1Part == b.col2Part))
        || (a.col2Part && (a.col2Part == b.col1Part || a.col2Part == b.col2Part));
  }

  // The line #aMCatNLO: 1 or 2 for S or H events and, for deltar_mode = 3,
  // DR3 with the kind of the event (0 is an S event) and the shower start
  bool isReal(const std::string& comments) const {
    std::istringstream lines(comments);
    std::string line, word;
    bool found = false, real = false;
    while (std::getline(lines, line)) {
      std::istringstream in(line);
      if (!(in >> word) || word != "#aMCatNLO") continue;
      if (found || !(in >> word) || (word != "1" && word != "2"))
        fail("invalid #aMCatNLO line");
      found = true;
      real = word == "2";
      bool labelled = false;
      while (in >> word) {
        if (word != "DR3") continue;
        int code;
        double start;
        if (mode != 3 || !(in >> code >> start) || (in >> word)
            || code < 0 || code > 2 || real != (code != 0)
            || !(std::abs(start - scalup) <= 5.1e-8 * scalup))
          fail("invalid DR3 label");
        labelled = true;
      }
      if (mode == 3 && !labelled) fail("missing DR3 label");
    }
    if (!found) fail("missing #aMCatNLO line");
    return real;
  }

  void checkLabels() const {
    if (int(typeSet[0].size()) != nLight - nWeak
        || int(typeSet[2].size()) != nWeak || int(typeSet[1].size()) != nHeavy)
      fail("wrong number of light, weak or heavy partons in the merging");
    for (int i = 3; i < int(original.size()); ++i) {
      const int type = std::abs(original[i].idPart) == 6 ? 1 : (weak[i] ? 2 : 0);
      if (original[i].scalePart > 0. && !typeSet[type].count(i + 2))
        fail("wrong type of particle " + std::to_string(i) + " in the merging");
    }
  }

  void finish(Outcome result) {
    if (result == Outcome::processVeto) ++nProcessVeto;
    if (result == Outcome::partonVeto) ++nPartonVeto;
    if (result == Outcome::lost) ++nLost;
    if (result == Outcome::accepted) ++nAccepted;
    pending = false;
  }
};

} // namespace mg5fxfx
#endif
#endif
