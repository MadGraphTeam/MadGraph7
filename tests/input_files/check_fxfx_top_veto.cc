// Fixed top-pair records through the matching class of the joint FxFx
// shower driver. Pythia supplies settings and particle data only: no init(),
// no next(), no shower. A gluon near a top must get the same decision as a
// hard parton of a real record and as a daughter of the top.
#include "Pythia8/Pythia.h"
#include "fxfx_delta.h"
#include <iostream>
#include <map>
using namespace Pythia8;

const double SCALE = 120., MT = 172.5, CUT = 30.;

struct Matching : mg5fxfx::DeltaMatching {
  PartonSystems systems;
  Matching(Pythia& p, Info& i) {
    infoPtr = &i; settingsPtr = &p.settings; particleDataPtr = &p.particleData;
    partonSystemsPtr = &systems; loggerPtr = &p.logger;
    workEvent.init("trimmed", particleDataPtr);
    if (!initAfterBeams()) throw std::runtime_error("initAfterBeams");
  }
};

static Vec4 leg(double pt, double y, double phi, double m) {
  const double mt = std::hypot(pt, m);
  return Vec4(pt * std::cos(phi), pt * std::sin(phi), mt * std::sinh(y), mt * std::cosh(y));
}

// n light Born jets with this pt. kind S/0 or W/F. The gluon at (pt, distance
// in rapidity from the top) is a hard leg or, for S and 0, radiated by the top.
static bool accepted(Pythia& p, int n, char kind, double pt, double distance, bool daughter) {
  const bool real = kind == 'W' || kind == 'F';
  const int mode = kind == 'S' ? 0 : 3;
  p.settings.mode("TimeShower:nPartonsInBorn", n + 2);
  p.settings.mode("Main:spareMode2", mode);
  std::vector<Vec4> jets;
  if (n) jets.push_back(leg(70., -1.5, 1.2, 0.));
  const Vec4 top = leg(150., .2, .4, MT), gluon = leg(pt, .2 + distance, .4, 0.);
  if (real) jets.push_back(gluon);
  Vec4 sum = top;
  for (const auto& j : jets) sum += j;
  const Vec4 anti(-sum.px(), -sum.py(), 0., std::sqrt(sum.pT2() + MT * MT));
  sum += anti;
  const double a = (sum.e() + sum.pz()) / 2, b = (sum.e() - sum.pz()) / 2;
  const int k = jets.size();
  std::vector<LHAParticle> part(1);
  auto add = [&](int id, bool in, int col, int acol, const Vec4& q, double m) {
    part.push_back(LHAParticle(id, in ? -1 : 1, in ? 0 : 1, in ? 0 : 2, col, acol,
                               q.px(), q.py(), q.pz(), q.e(), m, 0., 9., -1.));
  };
  add(2, true, 501, 0, Vec4(0, 0, a, a), 0.);
  add(-2, true, 0, 511, Vec4(0, 0, -b, b), 0.);
  add(6, false, 501 + k, 0, top, MT);
  add(-6, false, 0, 511, anti, MT);
  for (int i = 0; i < k; ++i) add(21, false, 501 + i, 502 + i, jets[i], 0.);
  LHAscales scales;
  scales.SCALUP = SCALE;
  for (int i = 1; i <= 4 + k; ++i) {
    if (i > 2) scales.attributes["pt_clust_" + std::to_string(i)] = SCALE - (i < 5 ? .001 : 0.);
    for (int j = 1; j <= 4 + k; ++j) {
      const auto &x = part[i], &y = part[j];
      if (i != j && ((x.col1Part && (x.col1Part == y.col1Part || x.col1Part == y.col2Part))
                     || (x.col2Part && (x.col2Part == y.col1Part || x.col2Part == y.col2Part))))
        scales.attributes["scalup_" + std::to_string(i) + "_" + std::to_string(j)] = SCALE;
    }
  }
  std::map<std::string, std::string> tags{{"npNLO", std::to_string(n)}, {"npLO", "-1"}};
  std::string comment = std::string("#aMCatNLO ") + (real ? "2" : "1");
  if (mode == 3) comment += std::string(" DR3 ") + (real ? kind == 'W' ? "1" : "2" : "0") + " 120.";
  Info& info = const_cast<Info&>(p.info);
  info.LHEFversionSave = 3;
  info.setLHEF3EventInfo(&tags, nullptr, nullptr, &scales, nullptr, nullptr, {}, {}, comment + "\n", 1.);
  info.setScalup(0, SCALE);
  Matching matching(p, info);
  double scale = -1.;
  matching.read(info, part, scale, 1.);
  Event process;
  process.init("process", &p.particleData);
  process.reset();
  process[0].e(13000.);
  process[0].m(13000.);
  process.append(2212, -12, 0, 0, 3, 0, 0, 0, 0., 0., 6500., 6500.);
  process.append(2212, -12, 0, 0, 4, 0, 0, 0, 0., 0., -6500., 6500.);
  for (int i = 1; i <= 4 + k; ++i) {
    const auto& q = part[i];
    process.append(q.idPart, i < 3 ? -21 : 23, i < 3 ? i : 3, i < 3 ? 0 : 4, 0, 0, q.col1Part, q.col2Part,
                   q.pxPart, q.pyPart, q.pzPart, q.ePart, q.mPart, q.scalePart > 0. ? q.scalePart : SCALE);
  }
  process[3].daughters(5, process.size() - 1);
  process[4].daughters(5, process.size() - 1);
  process.scale(SCALE);
  bool veto = matching.doVetoProcessLevel(process);
  if (!veto) {
    Event event = process;
    matching.systems.addSys();
    matching.systems.setInA(0, 3);
    matching.systems.setInB(0, 4);
    for (int i = 5; i < process.size(); ++i) matching.systems.addOut(0, i);
    if (daughter)
      matching.systems.addOut(0, event.append(21, 51, 5, 0, 0, 0, 601, 602, gluon, 0., 10.));
    veto = matching.doVetoPartonLevelEarly(event);
  }
  matching.result(!veto);
  return !veto;
}

int main(int, char** argv) {
  Pythia p(argv[1], false);
  p.settings.addFlag("MG7:matchWeakJets", false);
  for (const char* s : {"JetMatching:doFxFx = on", "JetMatching:merge = on", "JetMatching:qCutME = 10.",
       "JetMatching:qCut = 30.", "JetMatching:coneRadius = 1.", "JetMatching:etaJetMax = 1000.",
       "JetMatching:scheme = 1", "JetMatching:setMad = off", "JetMatching:doVeto = on",
       "JetMatching:doShowerKt = off", "JetMatching:nQmatch = 5", "JetMatching:nJetMax = 1",
       "JetMatching:exclusive = 2", "ProcessLevel:resonanceDecays = off", "PartonLevel:all = on",
       "PartonShowers:model = 1", "TimeShower:globalRecoil = on", "TimeShower:globalRecoilMode = 2",
       "Beams:setProductionScalesFromLHEF = on", "Beams:setDipoleShowerStartingScalesFromLHEF = on",
       "Print:quiet = on"})
    if (!p.readString(s)) return 2;
  auto check = [&](const char* name, bool got, bool want) {
    if (got != want) { std::cout << "FAIL " << name << std::endl; std::exit(1); }
  };
  for (double distance : {.2, .6, 3.}) for (double pt : {20., 40.}) {
    // Zero-jet sample: resolved radiation belongs to the one-jet sample.
    for (char kind : {'W', 'F'}) check("real record", accepted(p, 0, kind, pt, distance, false), pt < CUT);
    for (char kind : {'S', '0'}) check("top daughter", accepted(p, 0, kind, pt, distance, true), pt < CUT);
    // The highest multiplicity keeps emissions softer than its jet.
    check("one-jet daughter", accepted(p, 1, '0', pt, distance, true), true);
  }
  for (char kind : {'S', '0'}) check("Born record", accepted(p, 0, kind, 0., 0., false), true);
  std::cout << "PASS" << std::endl;
}
