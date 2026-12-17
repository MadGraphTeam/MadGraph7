// py_first.cc -- paired Sudakov probe: first emissions of the PYTHIA 8 shower
// of MG7 MC@NLO-Delta S (Born) events, with the production shower settings.
//
// The locked settings are a verbatim copy of the validation driver
// MadGraph7/tests/validation/deltar/shower.cc (which mirrors
// madgraph/various/mcatnlo_shower.py for unmerged QCD matching): MPI, QED,
// primordial kT and hadronisation off, heavy particles stable, PDF:pSet 13,
// Delta starting scales from the LHEF.  Nothing here vetoes or reweights:
// every ISR/FSR emission of the hard system (iSys = 0) is only recorded.
//
// Usage: py_first <events.lhe> <out.csv> <seed> [nevents]
//   <events.lhe> uncompressed; SCALUP / <scales> are used as written (the
//   reference run uses the native S scales, the continuation run a copy of
//   the file with the mode-3 ceiling written in by make_lhe.py).
//   Optional arguments after the seed are a count (0 = all rows) and
//   one of base, pdf15, nlo (PDF 15 plus 2-loop alpha_s) and p05.
// Output: one row per LHE event read (failed events flagged):
//   idx,ok,t1,kind1,side1,q1mg,qmaxmg,tmax,nem,nisr,nfsr,forced1,forced,process_scale
//   t1      evolution pT (Info::pTnow) of the first emission, -1 if none
//   kind1   1 ISR, 2 FSR, 0 none;  side1 0/1 beam side of a first ISR
//   q1mg    MG7 ordering-0 resolution of the first emitted parton:
//           min(beam kT, min_j min(Ek,Ej) sqrt(2(1-cos))) over the other
//           final coloured partons j, in the rest frame of the incoming
//           partons (shower.cc fsrKt, extended to ISR sisters)
//   qmaxmg  maximum of the same quantity over all emissions
//   tmax    maximum evolution pT; forced1 first emission is a forced
//           g -> QQbar of an incoming heavy quark; forced: any.

#include "Pythia8/Pythia.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace Pythia8;

static std::string lower(std::string t) {
  for (char& c : t) c = std::tolower(static_cast<unsigned char>(c));
  return t;
}
static std::string trim(const std::string& t) {
  size_t b = t.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  size_t e = t.find_last_not_of(" \t\r\n");
  return t.substr(b, e - b + 1);
}
static double fortranDouble(std::string t) {
  for (char& c : t) if (c == 'd' || c == 'D') c = 'e';
  return std::atof(t.c_str());
}
static std::string fmt(double x) {
  std::ostringstream os; os << std::setprecision(9) << x; return os.str();
}
static std::string blockText(const std::string& text, const std::string& tag) {
  std::string l = lower(text), t = lower(tag);
  size_t b = l.find("<" + t);
  if (b == std::string::npos) return "";
  b = l.find('>', b);
  if (b == std::string::npos) return "";
  size_t e = l.find("</" + t, b);
  if (e == std::string::npos) return "";
  return text.substr(b + 1, e - b - 1);
}

struct Header {
  std::map<std::string, std::string> runCard, contract;
  std::map<int, double> mcMasses, paramMass, paramWidth;
  int idA = 0, idB = 0;
  int nBornScan = -1;   // coloured final partons of the first event
  long nEvents = 0;
};

static bool readHeader(const std::string& path, Header& h) {
  std::ifstream in(path.c_str());
  if (!in) return false;
  std::string line, head;
  bool inInit = false, inEvent = false, firstDone = false;
  int initLine = 0, nup = -1, k = 0, ncol = 0;
  std::vector<int> st, m1, c1, c2;
  while (std::getline(in, line)) {
    std::string s = trim(line);
    if (!inInit && !inEvent && h.nEvents == 0 && s.compare(0, 5, "<init") == 0) {
      inInit = true; continue; }
    if (inInit) {
      if (s.compare(0, 7, "</init>") == 0) { inInit = false; continue; }
      if (s.empty() || s[0] == '<' || s[0] == '#') continue;
      if (initLine++ == 0) { std::istringstream ls(s); ls >> h.idA >> h.idB; }
      continue;
    }
    if (s.compare(0, 6, "<event") == 0) { inEvent = true; ++h.nEvents; nup = -1;
      k = 0; continue; }
    if (s.compare(0, 8, "</event>") == 0) { inEvent = false;
      if (!firstDone) { firstDone = true; h.nBornScan = ncol; } continue; }
    if (inEvent) {
      if (firstDone) continue;
      if (nup < 0) { std::istringstream ls(s); ls >> nup; continue; }
      if (k < nup) {
        std::istringstream ls(s); int id, ist, mo1, mo2, col1, col2;
        ls >> id >> ist >> mo1 >> mo2 >> col1 >> col2;
        if ((ist == 1 || ist == 2) && (col1 != 0 || col2 != 0)) ++ncol;
        ++k;
      }
      continue;
    }
    if (h.nEvents == 0) head += line + "\n";
  }
  std::istringstream rc(blockText(head, "MGRunCard"));
  while (std::getline(rc, line)) {
    line = line.substr(0, line.find('!'));
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string v = trim(line.substr(0, eq)), key = lower(trim(line.substr(eq + 1)));
    if (!key.empty() && key.find(' ') == std::string::npos) h.runCard[key] = v;
  }
  std::istringstream cs(blockText(head, "MCatNLOMatching"));
  while (std::getline(cs, line)) {
    line = line.substr(0, line.find('#'));
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    h.contract[lower(trim(line.substr(0, eq)))] = trim(line.substr(eq + 1));
  }
  std::istringstream mm(blockText(head, "MonteCarloMasses"));
  while (std::getline(mm, line)) {
    std::istringstream ls(line); int pdg; std::string m;
    if (ls >> pdg >> m) h.mcMasses[pdg] = fortranDouble(m);
  }
  std::string slha = blockText(head, "slha");
  if (slha.empty()) slha = blockText(head, "MGParamCard");
  std::istringstream ps(slha);
  std::string block;
  while (std::getline(ps, line)) {
    std::string l = lower(trim(line.substr(0, line.find('#'))));
    if (l.empty()) continue;
    std::istringstream ls(l); std::string w; ls >> w;
    if (w == "block") { ls >> block; continue; }
    if (w == "decay") { block = "decay"; int pdg; std::string width;
      if (ls >> pdg >> width) h.paramWidth[pdg] = fortranDouble(width); continue; }
    if (block == "mass") { std::string m; if (ls >> m)
      h.paramMass[std::atoi(w.c_str())] = fortranDouble(m); }
  }
  return true;
}

// Counts LHE events read so that every row is the LHE index.
class CountingLHEF : public LHAupLHEF {
public:
  CountingLHEF(Info* info, const char* file, long limit)
    : LHAupLHEF(info, file, nullptr, true, true), limit_(limit) {}
  bool setEvent(int process = 0) override {
    if (nRead_ >= limit_) return false;
    if (!LHAupLHEF::setEvent(process)) return false;
    ++nRead_;
    return true;
  }
  long nRead() const { return nRead_; }
private:
  long limit_, nRead_ = 0;
};

struct Rec {
  long idx = -1;
  double t1 = -1., q1 = -1., qmax = -1., tmax = -1., scale = -1.;
  int kind1 = 0, side1 = -1, nem = 0, nisr = 0, nfsr = 0, forced1 = 0, forced = 0;
};

class FirstHooks : public UserHooks {
public:
  explicit FirstHooks(const CountingLHEF* r) : reader_(r) {}
  Rec rec;
  bool canVetoProcessLevel() override { return true; }
  bool doVetoProcessLevel(Event& process) override {
    rec = Rec(); lastTry_ = -1;
    rec.idx = reader_->nRead() - 1;
    rec.scale = process.scale();
    return false;
  }
  // End of a parton-level try: if this try recorded nothing, forget any
  // emissions left over from an earlier, failed try of the same event.
  bool canVetoPartonLevel() override { return true; }
  bool doVetoPartonLevel(const Event&) override { sync(); return false; }
  bool canVetoISREmission() override { return true; }
  bool doVetoISREmission(int sizeOld, const Event& event, int iSys) override {
    sync();
    if (iSys != 0) return false;
    int iMot = 0, iSis = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() == -41) iMot = i;
      else if (event[i].status() == 43) iSis = i;
    }
    int side = (iMot > 0 && event[iMot].pz() < 0.) ? 1 : 0;
    bool forced = false;
    double t = infoPtr->pTnow();
    if (iMot > 0 && event[iMot].id() == 21) {
      int iDau = event[iMot].daughter2();
      int idD = (iDau > 0) ? event[iDau].idAbs() : 0;
      if (idD == 4 || idD == 5) {
        double m = (idD == 4) ? std::max(1.2, particleDataPtr->m0(4))
                              : std::max(4.0, particleDataPtr->m0(5));
        if (t * t <= 2. * m * m * (1. + 1e-9)) forced = true;
      }
    }
    record(1, t, iSis > 0 ? resolution(event, iSis) : -1., side, forced);
    return false;
  }
  bool canVetoFSREmission() override { return true; }
  bool doVetoFSREmission(int sizeOld, const Event& event, int iSys,
    bool inResonance) override {
    sync();
    if (inResonance || iSys != 0) return false;
    int iRad = 0, iEmt = 0;
    for (int i = sizeOld; i < event.size(); ++i)
      if (event[i].status() == 51) { if (iRad == 0) iRad = i; else iEmt = i; }
    double q = -1.;
    if (iEmt > 0) q = resolution(event, iEmt);
    if (iRad > 0 && iEmt > 0) q = std::min(q, resolution(event, iRad));
    record(2, infoPtr->pTnow(), q, -1, false);
    return false;
  }
private:
  // MG7 ordering-0 resolution of parton k: beam kT, or the Durham-like
  // min(Ek,Ej) sqrt(2(1-cos)) to any other final coloured parton, in the
  // rest frame of the current incoming partons of the hard system.
  double resolution(const Event& event, int k) const {
    int inA = partonSystemsPtr->getInA(0), inB = partonSystemsPtr->getInB(0);
    if (inA <= 0 || inB <= 0) return -1.;
    Vec4 frame = event[inA].p() + event[inB].p();
    Vec4 pk = event[k].p(); pk.bstback(frame);
    double res = pk.pT();
    for (int j = 1; j < event.size(); ++j) {
      if (j == k || !event[j].isFinal() || event[j].colType() == 0) continue;
      Vec4 pj = event[j].p(); pj.bstback(frame);
      double ang = 1. - (pk.px() * pj.px() + pk.py() * pj.py() + pk.pz() * pj.pz())
        / (pk.pAbs() * pj.pAbs());
      res = std::min(res, std::min(pk.e(), pj.e()) * std::sqrt(std::max(0., 2. * ang)));
    }
    return res;
  }
  void sync() {
    long now = infoPtr->getCounter(14);
    if (now == lastTry_) return;
    lastTry_ = now;
    long idx = rec.idx; double sc = rec.scale;
    rec = Rec(); rec.idx = idx; rec.scale = sc;
  }
  void record(int kind, double t, double q, int side, bool forced) {
    if (rec.nem == 0) { rec.kind1 = kind; rec.t1 = t; rec.q1 = q; rec.side1 = side;
      rec.forced1 = forced ? 1 : 0; }
    ++rec.nem; if (kind == 1) ++rec.nisr; else ++rec.nfsr;
    if (forced) rec.forced = 1;
    rec.tmax = std::max(rec.tmax, t);
    rec.qmax = std::max(rec.qmax, q);
  }
  const CountingLHEF* reader_;
  long lastTry_ = -1;
};

int main(int argc, char** argv) {
  if (argc < 4 || argc > 6) {
    std::cerr << "usage: py_first <events.lhe> <out.csv> <seed> [nevents [base|pdf15|nlo|p05]]\n";
    return 1;
  }
  std::string lhePath = argv[1], out = argv[2];
  int seed = std::atoi(argv[3]);
  Header h;
  if (!readHeader(lhePath, h) || h.nEvents == 0) {
    std::cerr << "Error: cannot read " << lhePath << "\n"; return 1; }
  long limit = argc > 4 ? std::atol(argv[4]) : 0;
  long nShower = limit > 0 ? std::min<long>(limit, h.nEvents) : h.nEvents;
  std::string variant = argc > 5 ? argv[5] : "base";
  if (variant != "base" && variant != "pdf15" && variant != "nlo" && variant != "p05")
    return 1;
  auto cval = [&](const std::string& k) { auto it = h.contract.find(k);
    return it == h.contract.end() ? std::string() : it->second; };
  int nBorn = h.nBornScan;
  // As shower.cc: the contract value only when it is a valid count.
  if (!cval("born_coloured_partons").empty()
      && std::atoi(cval("born_coloured_partons").c_str()) >= 0)
    nBorn = std::atoi(cval("born_coloured_partons").c_str());
  std::string delta = lower(cval("mcatnlo_delta"));
  if (delta.empty()) delta = lower(h.runCard["mcatnlo_delta"]);
  bool deltaScales = (delta == "t" || delta == "true" || delta == ".true." || delta == "1");
  if (!deltaScales) { std::cerr << "Error: not a MC@NLO-Delta file\n"; return 1; }

  // ---- locked production settings (verbatim from shower.cc) ----
  std::vector<std::pair<std::string, std::string> > lk = {
    {"Beams:frameType", "5"}, {"Check:epTolErr", "0.001"},
    {"Next:numberCount", "0"}, {"Next:numberShowEvent", "0"},
    {"Next:numberShowLHA", "0"}, {"Next:numberShowProcess", "0"},
    {"Next:numberShowInfo", "0"}, {"Init:showChangedParticleData", "off"},
    {"PartonLevel:FSR", "on"}, {"PartonLevel:ISR", "on"},
    {"PartonShowers:model", "1"},
    {"TimeShower:pTmaxMatch", "1"}, {"SpaceShower:pTmaxMatch", "1"},
    {"TimeShower:pTmaxFudge", "1.0"}, {"SpaceShower:pTmaxFudge", "1.0"},
    {"TimeShower:globalRecoil", "on"}, {"TimeShower:nMaxGlobalRecoil", "1"},
    {"TimeShower:globalRecoilMode", "2"}, {"TimeShower:nMaxGlobalBranch", "1"},
    {"TimeShower:nPartonsInBorn", std::to_string(nBorn)},
    {"TimeShower:limitPTmaxGlobal", "on"}, {"TimeShower:dampenBeamRecoil", "off"},
    {"TimeShower:weightGluonToQuark", "1"}, {"TimeShower:recoilDeadCone", "on"},
    {"SpaceShower:rapidityOrder", "off"}, {"SpaceShower:dipoleRecoil", "off"},
    {"Beams:setProductionScalesFromLHEF", "on"},
    {"Beams:setDipoleShowerStartingScalesFromLHEF", "on"},
    {"SpaceShower:MEcorrections", "off"}, {"TimeShower:MEextended", "off"},
    {"TimeShower:MEcorrections", "on"}, {"TimeShower:MEafterFirst", "off"},
    {"TimeShower:QEDshowerByQ", "off"}, {"TimeShower:QEDshowerByL", "off"},
    {"TimeShower:QEDshowerByOther", "off"}, {"TimeShower:QEDshowerByGamma", "off"},
    {"SpaceShower:QEDshowerByQ", "off"}, {"SpaceShower:QEDshowerByL", "off"},
    {"TimeShower:mMaxGamma", "10."}, {"JetMatching:doFxFx", "off"},
    {"TimeShower:alphaSvalue", "0.118"}, {"TimeShower:alphaSorder", "1"},
    {"TimeShower:alphaSuseCMW", "off"}, {"TimeShower:alphaEMorder", "0"},
    {"SpaceShower:alphaSvalue", "0.118"}, {"SpaceShower:alphaSorder", "1"},
    {"SpaceShower:alphaSuseCMW", "off"}, {"SpaceShower:alphaEMorder", "0"},
    {"PDF:pSet", "13"},
    {"PartonLevel:MPI", "off"}, {"BeamRemnants:primordialKT", "off"},
    {"HadronLevel:all", "off"},
    {"Random:setSeed", "on"}, {"Random:seed", std::to_string(seed)}};
  if (variant == "pdf15" || variant == "nlo")
    lk.push_back({"PDF:pSet", "15"});
  if (variant == "nlo") {
    for (std::string shower : {"TimeShower:", "SpaceShower:"}) {
      lk.push_back({shower+"alphaSorder", "2"});
      lk.push_back({shower+"alphaSvalue", "0.119"});
    }
  }
  if (variant == "p05") lk.push_back({"SpaceShower:pT0Ref", "0.5"});
  for (const auto& kv : h.mcMasses)
    if (kv.first != 21) lk.push_back({std::to_string(kv.first) + ":m0", fmt(kv.second)});
  for (int pdg : {6, 23, 24, 25}) {
    if (h.paramMass.count(pdg)) lk.push_back({std::to_string(pdg) + ":m0", fmt(h.paramMass[pdg])});
    if (h.paramWidth.count(pdg)) lk.push_back({std::to_string(pdg) + ":mWidth", fmt(h.paramWidth[pdg])});
  }
  for (int pdg : {6, 23, 24, 25}) lk.push_back({std::to_string(pdg) + ":mayDecay", "off"});

  Pythia pythia("", false);
  // Output control only (no physics): silence the init banners.
  pythia.readString("Print:quiet = on");
  for (const auto& kv : lk)
    if (!pythia.readString(kv.first + " = " + kv.second)) {
      std::cerr << "Error: rejected " << kv.first << "\n"; return 1; }
  auto reader = std::make_shared<CountingLHEF>(const_cast<Info*>(&pythia.info),
    lhePath.c_str(), nShower);
  pythia.setLHAupPtr(reader);
  auto hooks = std::make_shared<FirstHooks>(reader.get());
  pythia.setUserHooksPtr(hooks);
  if (!pythia.init()) { std::cerr << "Error: init failed\n"; return 1; }
  // Record the actual values of the IR-relevant parameters.
  std::cerr << "PY8 pTmin ISR " << pythia.settings.parm("SpaceShower:pTmin")
            << " FSR " << pythia.settings.parm("TimeShower:pTmin")
            << " pT0Ref " << pythia.settings.parm("SpaceShower:pT0Ref")
            << " ecmPow " << pythia.settings.parm("SpaceShower:ecmPow")
            << " nBorn " << nBorn << " variant " << variant
            << " pdf " << pythia.settings.word("PDF:pSet")
            << " alphaS " << pythia.settings.parm("SpaceShower:alphaSvalue")
            << " order " << pythia.settings.mode("SpaceShower:alphaSorder") << "\n";

  std::ofstream os(out.c_str());
  os << "idx,ok,t1,kind1,side1,q1mg,qmaxmg,tmax,nem,nisr,nfsr,forced1,forced,process_scale\n";
  os << std::setprecision(10);
  long lastIdx = -1, nFail = 0;
  const char* failRow = ",0,-1,0,-1,-1,-1,-1,0,0,0,0,0,-1\n";
  while (true) {
    bool ok = pythia.next();
    long idx = reader->nRead() - 1;
    if (!ok && pythia.info.atEndOfFile()) break;
    for (long i = lastIdx + 1; i < idx; ++i) { os << i << failRow; ++nFail; }
    if (!ok) {
      if (idx > lastIdx) { os << idx << failRow; ++nFail; lastIdx = idx; }
      if (idx >= nShower - 1) break;
      continue;
    }
    const Rec& r = hooks->rec;
    if (r.idx != idx) { std::cerr << "Error: index mismatch " << r.idx << " " << idx << "\n"; return 2; }
    os << idx << ",1," << r.t1 << "," << r.kind1 << "," << r.side1 << "," << r.q1 << ","
       << r.qmax << "," << r.tmax << "," << r.nem << "," << r.nisr << "," << r.nfsr << ","
       << r.forced1 << "," << r.forced << "," << r.scale << "\n";
    lastIdx = idx;
    if (idx >= nShower - 1) break;
  }
  std::cerr << "PY8 done events " << lastIdx + 1 << " failed " << nFail << "\n";
  return nFail == 0 && lastIdx + 1 == nShower && os.good() ? 0 : 2;
}
