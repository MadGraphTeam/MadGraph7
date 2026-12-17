// shower.cc -- validation-only Pythia8 analysis driver for unmerged MG7
// MC@NLO, MC@NLO-Delta and MC@NLO-Delta_r event files.
//
// Showers a standard (uncompressed) LHE file with one fixed, locked Pythia8
// configuration that mirrors madgraph/various/mcatnlo_shower.py
// (pythia8_settings) for unmerged QCD matching, with MPI, QED radiation,
// primordial kT and hadronisation switched off and heavy particles stable.
// Writes one CSV row per LHE event read (failed events included and
// flagged), plus a summary file with the configuration, the verification of
// the locked settings, the counters and the normalisation.
//
// It does not modify any weight: every row carries the original signed LHE
// weight (XWGTUP) and the S/H tag of the event. See README_shower.md.
//
// Build and usage: README_shower.md, or run without arguments.

#include "Pythia8/Pythia.h"
#include "fjcore.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace Pythia8;

static const char* DRIVER_VERSION = "deltar-shower-1";
static const double NaN = std::numeric_limits<double>::quiet_NaN();

//==========================================================================
// Small helpers.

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

static bool asBool(const std::string& v, bool& out) {
  std::string l = lower(trim(v));
  if (l == "t" || l == "true" || l == ".true." || l == "on" || l == "yes"
      || l == "1") { out = true; return true; }
  if (l == "f" || l == "false" || l == ".false." || l == "off" || l == "no"
      || l == "0") { out = false; return true; }
  return false;
}

static std::string fmt(double x) {
  if (std::isnan(x)) return "nan";
  std::ostringstream os;
  os << std::setprecision(9) << x;
  return os.str();
}

//==========================================================================
// Pre-scan of the LHE file: header information and compact per-event data,
// read independently of Pythia.

struct LheEvent {
  double weight = 0.;     // XWGTUP, as written
  double scalup = 0.;     // SCALUP
  int nup = 0;
  int isorh = 0;          // #aMCatNLO tag: 1 = S, 2 = H, 0 = absent
  int nColProd = 0;       // coloured production-level final-state partons
  int npnlo = -1;         // npNLO attribute, -1 if absent
  bool hasScales = false; // <scales ...> present
  int dr3 = -1;           // deltar_mode 3 class: 0 S0, 1 W, 2 F (-1 absent)
  double dr3Scale = NaN;  // deltar_mode 3 continuation ceiling ("DR3 k q")
};

struct LheFile {
  std::string path;
  uint64_t fnv = 1469598103934665603ULL;   // FNV-1a 64 of the file
  uint64_t bytes = 0;
  std::string header;
  std::map<std::string, std::string> runCard;        // name -> value
  std::map<std::string, std::string> contract;       // MCatNLOMatching
  bool hasContract = false;
  std::map<int, double> mcMasses, paramMass, paramWidth;
  int idA = 0, idB = 0, idwtup = 0;
  double eA = 0., eB = 0., xsecInit = 0.;
  std::vector<LheEvent> events;
};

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

static void parseHeader(LheFile& f) {
  // run_card: "value = name ! comment".
  std::istringstream rc(blockText(f.header, "MGRunCard"));
  std::string line;
  while (std::getline(rc, line)) {
    line = line.substr(0, line.find('!'));
    line = line.substr(0, line.find('#'));
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string v = trim(line.substr(0, eq)), k = lower(trim(line.substr(eq + 1)));
    if (!k.empty() && k.find(' ') == std::string::npos) f.runCard[k] = v;
  }
  // MC@NLO matching contract: "name = value".
  std::string ctext = blockText(f.header, "MCatNLOMatching");
  f.hasContract = !ctext.empty();
  std::istringstream cs(ctext);
  while (std::getline(cs, line)) {
    line = line.substr(0, line.find('#'));
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    f.contract[lower(trim(line.substr(0, eq)))] = trim(line.substr(eq + 1));
  }
  // Monte Carlo masses: "pdg mass".
  std::istringstream mm(blockText(f.header, "MonteCarloMasses"));
  while (std::getline(mm, line)) {
    std::istringstream ls(line);
    int pdg; std::string m;
    if (ls >> pdg >> m) f.mcMasses[pdg] = fortranDouble(m);
  }
  // Param card (slha or MGParamCard): BLOCK MASS and DECAY lines.
  std::string slha = blockText(f.header, "slha");
  if (slha.empty()) slha = blockText(f.header, "MGParamCard");
  std::istringstream ps(slha);
  std::string block;
  while (std::getline(ps, line)) {
    std::string l = lower(trim(line.substr(0, line.find('#'))));
    if (l.empty()) continue;
    std::istringstream ls(l);
    std::string w; ls >> w;
    if (w == "block") { ls >> block; continue; }
    if (w == "decay") {
      block = "decay";
      int pdg; std::string width;
      if (ls >> pdg >> width) f.paramWidth[pdg] = fortranDouble(width);
      continue;
    }
    if (block == "mass") {
      std::string m;
      if (ls >> m) f.paramMass[std::atoi(w.c_str())] = fortranDouble(m);
    }
  }
}

static int attributeInt(const std::string& tag, const std::string& name) {
  size_t p = tag.find(name);
  if (p == std::string::npos) return -1;
  p = tag.find('=', p);
  if (p == std::string::npos) return -1;
  ++p;
  while (p < tag.size() && (tag[p] == ' ' || tag[p] == '"' || tag[p] == '\''))
    ++p;
  return std::atoi(tag.c_str() + p);
}

static bool scanLhe(const std::string& path, LheFile& f) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) { std::cerr << "Error: cannot open " << path << "\n"; return false; }
  f.path = path;
  int c0 = in.get(), c1 = in.get();
  if (c0 == 0x1f && c1 == 0x8b) {
    std::cerr << "Error: " << path << " is gzip-compressed; this Pythia8 was "
              << "built without gzip support. Decompress it first.\n";
    return false;
  }
  in.clear(); in.seekg(0);
  std::string line, tag;
  enum { HEAD, INIT, OUT, EVENT } state = HEAD;
  std::vector<std::string> block;
  std::ostringstream head;
  int initLine = 0;
  while (std::getline(in, line)) {
    f.bytes += line.size() + 1;
    for (unsigned char c : line) { f.fnv ^= c; f.fnv *= 1099511628211ULL; }
    f.fnv ^= '\n'; f.fnv *= 1099511628211ULL;
    std::string s = trim(line);
    if (state == HEAD) {
      if (s.compare(0, 6, "<init>") == 0 || s.compare(0, 6, "<init ") == 0) {
        state = INIT; initLine = 0; continue; }
      head << line << "\n";
      continue;
    }
    if (state == INIT) {
      if (s.compare(0, 7, "</init>") == 0) { state = OUT; continue; }
      if (s.empty() || s[0] == '<' || s[0] == '#') continue;
      std::istringstream ls(s);
      if (initLine == 0) {
        ls >> f.idA >> f.idB >> f.eA >> f.eB;
        int d; ls >> d >> d >> d >> d >> f.idwtup;
      } else if (initLine == 1) {
        ls >> f.xsecInit;
      }
      ++initLine;
      continue;
    }
    if (state == OUT) {
      if (s.compare(0, 7, "<event>") == 0 || s.compare(0, 7, "<event ") == 0) {
        state = EVENT; tag = s; block.clear();
      }
      continue;
    }
    // EVENT
    if (s.compare(0, 8, "</event>") != 0) { block.push_back(line); continue; }
    state = OUT;
    LheEvent ev;
    ev.npnlo = attributeInt(tag, "npNLO");
    size_t k = 0;
    while (k < block.size() && trim(block[k]).empty()) ++k;
    if (k < block.size()) {
      std::istringstream ls(block[k]);
      int idprup;
      ls >> ev.nup >> idprup >> ev.weight >> ev.scalup;
      int nin = 0;
      std::vector<std::vector<double> > parts;
      for (int i = 0; i < ev.nup && k + 1 + i < block.size(); ++i) {
        std::istringstream ps(block[k + 1 + i]);
        std::vector<double> v(6);
        for (int j = 0; j < 6; ++j) ps >> v[j];
        parts.push_back(v);
        if (int(v[1]) == -1) ++nin;
      }
      for (const auto& v : parts) {
        int st = int(v[1]), m1 = int(v[2]);
        if ((st == 1 || st == 2) && m1 >= 1 && m1 <= std::max(nin, 1)
            && (int(v[4]) != 0 || int(v[5]) != 0)) ++ev.nColProd;
      }
      for (size_t i = k + 1 + ev.nup; i < block.size(); ++i) {
        std::string t = trim(block[i]);
        if (t.compare(0, 9, "#aMCatNLO") == 0) {
          std::istringstream ts(t.substr(9));
          ts >> ev.isorh;
          size_t d3 = t.find(" DR3 ");
          if (d3 != std::string::npos) {
            std::istringstream ds(t.substr(d3 + 5));
            std::string q3;
            if (ds >> ev.dr3 >> q3) ev.dr3Scale = fortranDouble(q3);
            else { ev.dr3 = -1; ev.dr3Scale = NaN; }
          }
        } else if (t.compare(0, 7, "<scales") == 0) {
          ev.hasScales = true;
        }
      }
    }
    f.events.push_back(ev);
  }
  f.header = head.str();
  parseHeader(f);
  return true;
}

//==========================================================================
// LHE reader that counts the events Pythia reads, so that every event read
// is accounted for (Pythia may read several in one next() after an error).

class CountingLHEF : public LHAupLHEF {
public:
  CountingLHEF(Info* info, const char* file, bool setScales, long limit)
    : LHAupLHEF(info, file, nullptr, true, setScales), limit_(limit) {}
  bool setEvent(int process = 0) override {
    for (;;) {
      if (nRead_ >= limit_) return false;
      if (!LHAupLHEF::setEvent(process)) return false;
      ++nRead_;
      // Opt-in (--h-global-recoil off): pass only the selected file
      // indices to this Pythia instance; the others are skipped.
      if (!keep_ || (*keep_)[nRead_ - 1]) return true;
    }
  }
  long nRead() const { return nRead_; }
  void keepOnly(const std::vector<char>* keep) { keep_ = keep; }
private:
  long limit_, nRead_ = 0;
  const std::vector<char>* keep_ = nullptr;
};

//==========================================================================
// Opt-in continuation ceiling (--ceiling audit|clamp). The ceiling q of an
// event is the deltar_mode 3 value "DR3 <class> <q>" of the #aMCatNLO line,
// else SCALUP > 0, else the process scale Pythia derived from the event.
// clamp lowers, before showering, every start scale above q: the process
// scale, the scales of the coloured hard-system partons and the scalup_*
// dipole scales that the FSR reads again at prepare(). With the locked
// pTmaxMatch = 1, pTmaxFudge = 1 and limitPTmaxGlobal = on every ISR and FSR
// evolution of the hard system then starts at or below q. Nothing is
// vetoed, except with veto (--ceiling veto, implies clamp): an FSR emission
// of the hard system whose MG7-like resolution (fsrKtMax below) exceeds q is
// vetoed and the evolution continues, so the continuation is also ordered
// in MG7's variable. Every accepted ISR/FSR emission of the hard system is recorded
// (evolution pT from Info::pTnow) for the last parton-level try and
// compared with q. Non-positive scales are left alone (they switch a
// radiator off in Pythia). The LHE stores scales with 8 significant digits:
// excesses up to CEIL_TOL are rounding, kept as they are and tolerated.

static const double CEIL_TOL = 1e-7;

struct CeilingEvent {
  long index = -1;
  double q = NaN, scaleIn = NaN, scaleOut = NaN, excess = 0.;
  int src = 0, nClamp = 0, nNonPositive = 0;
  int heavy[2] = {0, 0};  // 10*|id| + 1 regular, 2 compressed, 3 frozen
  int nIsr = 0, nFsr = 0, nOther = 0, nViol = 0, nForced = 0, nGlobal = 0;
  int nConv = 0, kind1 = 0, global1 = -1;
  int nIsrSide[2] = {0, 0}, forced1Side[2] = {-1, -1};
  double t1 = NaN, tmax = 0., isrKinMax = 0.;
  // Diagnostic: MG7's resolution of each FSR-emitted parton, the minimum
  // over its sectors of the beam kT and min(Ei,Ej) sqrt(2(1-cos)) to every
  // other final coloured parton, in the rest frame of the current incoming
  // partons (deltar_first.f90). Maximum over the FSR emissions.
  double fsrKtMax = 0.;
  int nVeto = 0;   // FSR emissions vetoed (--ceiling veto)
};

class CeilingHooks : public UserHooks {
public:
  CeilingHooks(bool clamp, bool veto, double factor,
    const std::vector<LheEvent>& ev, const CountingLHEF* reader)
    : clamp_(clamp), veto_(veto), factor_(factor), ev_(ev), reader_(reader) {}
  const CeilingEvent& record() const { return rec_; }

  bool canVetoProcessLevel() override { return true; }
  bool doVetoProcessLevel(Event& process) override {
    rec_ = CeilingEvent();
    lastTry_ = -1;
    long k = reader_->nRead() - 1;
    rec_.index = k;
    const LheEvent* e = (k >= 0 && k < long(ev_.size())) ? &ev_[k] : nullptr;
    double q = process.scale();
    rec_.src = 3;
    if (e && e->dr3 >= 0 && e->dr3Scale > 0.) { q = e->dr3Scale; rec_.src = 1; }
    else if (e && e->scalup > 0.) { q = e->scalup; rec_.src = 2; }
    q *= factor_;
    rec_.q = q;
    rec_.scaleIn = process.scale();
    auto lower = [&](double s) -> bool {
      if (s <= 0.) { ++rec_.nNonPositive; return false; }
      if (!(s > q)) return false;
      rec_.excess = std::max(rec_.excess, s / q - 1.);
      if (s <= q * (1. + CEIL_TOL)) return false;
      if (clamp_) ++rec_.nClamp;
      return clamp_;
    };
    if (lower(process.scale())) process.scale(q);
    for (int i = 1; i < process.size(); ++i) {
      int m1 = process[i].mother1();
      bool in = (m1 == 1 || m1 == 2) && process[i].status() < 0;
      bool out = (m1 == 3 || m1 == 4) && i > 4;
      if ((in || out) && process[i].colType() != 0
          && lower(process[i].scale())) process[i].scale(q);
    }
    if (infoPtr->scales)
      for (auto& kv : infoPtr->scales->attributes)
        if (kv.first.compare(0, 7, "scalup_") == 0 && lower(kv.second))
          kv.second = q;
    rec_.scaleOut = process.scale();
    // Incoming c/b legs: start scale against Pythia's thresholds
    // (SimpleSpaceShower: no evolution below 1.1 m^2, forced g -> QQbar
    // below 2 m^2, m = max(1.2, m_c), max(4.0, m_b)).
    for (int side = 0; side < 2 && 3 + side < process.size(); ++side) {
      int ida = process[3 + side].idAbs();
      if (ida != 4 && ida != 5) continue;
      double m = (ida == 4) ? std::max(1.2, particleDataPtr->m0(4))
                            : std::max(4.0, particleDataPtr->m0(5));
      double t = std::min(process.scale(), process[3 + side].scale());
      rec_.heavy[side] = 10 * ida + ((t * t < 1.1 * m * m) ? 3
        : (t * t < 2. * m * m) ? 2 : 1);
    }
    return false;
  }

  bool canVetoISREmission() override { return true; }
  bool doVetoISREmission(int sizeOld, const Event& event, int iSys) override {
    sync();
    if (iSys != 0) { ++rec_.nOther; return false; }
    double t = infoPtr->pTnow();
    int iMot = 0, iSis = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() == -41) iMot = i;
      else if (event[i].status() == 43) iSis = i;
    }
    if (iSis > 0) rec_.isrKinMax = std::max(rec_.isrKinMax, event[iSis].pT());
    int side = (iMot > 0 && event[iMot].pz() < 0.) ? 1 : 0;
    bool forced = false;
    if (iMot > 0 && event[iMot].id() == 21) {
      int iDau = event[iMot].daughter2();
      int idD = (iDau > 0) ? event[iDau].idAbs() : 0;
      if (idD >= 1 && idD <= 5) ++rec_.nConv;
      if (idD == 4 || idD == 5) {
        double m = (idD == 4) ? std::max(1.2, particleDataPtr->m0(4))
                              : std::max(4.0, particleDataPtr->m0(5));
        if (t * t <= 2. * m * m * (1. + 1e-9)) { ++rec_.nForced; forced = true; }
      }
    }
    if (rec_.nIsrSide[side]++ == 0) rec_.forced1Side[side] = forced ? 1 : 0;
    accept(1, t, -1);
    return false;
  }

  bool canVetoFSREmission() override { return true; }
  bool doVetoFSREmission(int sizeOld, const Event& event, int iSys,
    bool inResonance) override {
    sync();
    if (inResonance || iSys != 0) { ++rec_.nOther; return false; }
    int iRad = 0, iEmt = 0, i52 = 0, n52 = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() == 51) { if (iRad == 0) iRad = i; else iEmt = i; }
      if (event[i].status() == 52) { ++n52; i52 = i; }
    }
    int inA = partonSystemsPtr->getInA(0), inB = partonSystemsPtr->getInB(0);
    double res = -1.;
    if (iEmt > 0 && inA > 0 && inB > 0) {
      Vec4 frame = event[inA].p() + event[inB].p();
      Vec4 pk = event[iEmt].p();
      pk.bstback(frame);
      res = pk.pT();
      for (int j = 1; j < event.size(); ++j) {
        if (j == iEmt || !event[j].isFinal() || event[j].colType() == 0)
          continue;
        Vec4 pj = event[j].p();
        pj.bstback(frame);
        double ang = 1. - (pk.px() * pj.px() + pk.py() * pj.py()
          + pk.pz() * pj.pz()) / (pk.e() * pj.e());
        res = std::min(res, std::min(pk.e(), pj.e())
          * std::sqrt(std::max(0., 2. * ang)));
      }
    }
    if (veto_ && res > rec_.q * (1. + CEIL_TOL)) { ++rec_.nVeto; return true; }
    if (res >= 0.) rec_.fsrKtMax = std::max(rec_.fsrKtMax, res);
    // Local recoil copies one colour partner; global recoil copies all
    // other hard final-state particles.
    bool global = n52 >= 2;
    if (n52 == 1 && iRad > 0) {
      const Particle& a = event[event[iRad].mother1()];
      const Particle& b = event[event[i52].mother1()];
      global = !((a.col() > 0 && a.col() == b.acol())
                 || (a.acol() > 0 && a.acol() == b.col()));
    }
    if (global) ++rec_.nGlobal;
    accept(2, infoPtr->pTnow(), global ? 1 : 0);
    return false;
  }

private:
  // A new parton-level try (Info counter 14) restarts the emission record.
  void sync() {
    long now = infoPtr->getCounter(14);
    if (now == lastTry_) return;
    lastTry_ = now;
    rec_.nIsr = rec_.nFsr = rec_.nOther = rec_.nViol = rec_.nForced = 0;
    rec_.nGlobal = rec_.nConv = rec_.kind1 = rec_.nVeto = 0;
    rec_.global1 = -1;
    rec_.nIsrSide[0] = rec_.nIsrSide[1] = 0;
    rec_.forced1Side[0] = rec_.forced1Side[1] = -1;
    rec_.t1 = NaN;
    rec_.tmax = rec_.isrKinMax = rec_.fsrKtMax = 0.;
  }
  void accept(int kind, double t, int global) {
    if (kind == 1) ++rec_.nIsr; else ++rec_.nFsr;
    if (rec_.kind1 == 0) { rec_.kind1 = kind; rec_.t1 = t; }
    if (kind == 2 && rec_.global1 < 0) rec_.global1 = global;
    rec_.tmax = std::max(rec_.tmax, t);
    if (t > rec_.q * (1. + CEIL_TOL)) ++rec_.nViol;
  }
  bool clamp_, veto_;
  double factor_;
  const std::vector<LheEvent>& ev_;
  const CountingLHEF* reader_;
  CeilingEvent rec_;
  long lastTry_ = -1;
};

static std::string eventClass(const LheEvent& e) {
  if (e.dr3 == 0) return "S0";
  if (e.dr3 == 1) return "W";
  if (e.dr3 == 2) return "F";
  return e.isorh == 1 ? "S" : e.isorh == 2 ? "H" : "?";
}

// Per-class counters of the opt-in loop.
struct ClassCount {
  long n = 0, ok = 0, failed = 0, lost = 0, retried = 0, tries = 0;
  long empty = 0, viol = 0, violEmissions = 0, clamped = 0, rounding = 0;
  long nIsr = 0, nFsr = 0, forced = 0, global = 0, firstFsr = 0;
  long globalFirst = 0, conv = 0, frozen = 0, compressed = 0, nonPositive = 0;
  long frozenIsr = 0, compressedIsr = 0, compressedForced1 = 0, vetoed = 0;
  double sumW = 0., tmaxRatio = 0., excess = 0., isrKt = 0., fsrKt = 0.;
  std::map<std::string, long> messages;
};

//==========================================================================
// Settings with a record of their origin, verified after init.

struct Setting { std::string key, value, origin; bool verify = true; };

static bool checkSetting(Pythia& p, const std::string& key,
  const std::string& value, std::string& actual) {
  std::string k = lower(key);
  size_t colon = k.find(':');
  if (colon != std::string::npos && colon > 0
      && k.find_first_not_of("-0123456789") == colon) {
    int id = std::atoi(k.substr(0, colon).c_str());
    std::string prop = k.substr(colon + 1);
    if (prop == "m0") { actual = fmt(p.particleData.m0(id));
      return std::fabs(p.particleData.m0(id) - std::atof(value.c_str()))
        <= 1e-9 * std::max(1., std::fabs(p.particleData.m0(id))); }
    if (prop == "mwidth") { actual = fmt(p.particleData.mWidth(id));
      return std::fabs(p.particleData.mWidth(id) - std::atof(value.c_str()))
        <= 1e-9 * std::max(1., std::fabs(p.particleData.mWidth(id))); }
    if (prop == "maydecay") { bool want = false, got
        = p.particleData.mayDecay(id); actual = got ? "on" : "off";
      return asBool(value, want) && want == got; }
    actual = "unchecked"; return true;
  }
  Settings& s = p.settings;
  if (s.isFlag(key)) { bool want = false, got = s.flag(key);
    actual = got ? "on" : "off"; return asBool(value, want) && want == got; }
  if (s.isMode(key)) { actual = std::to_string(s.mode(key));
    return s.mode(key) == std::atoi(value.c_str()); }
  if (s.isParm(key)) { actual = fmt(s.parm(key));
    return std::fabs(s.parm(key) - std::atof(value.c_str()))
      <= 1e-9 * std::max(1., std::fabs(s.parm(key))); }
  if (s.isWord(key)) { actual = s.word(key); return actual == value; }
  actual = "unknown setting";
  return false;
}

//==========================================================================
// Observables.

struct Obs {
  // Lepton pair (Drell-Yan like): leading lepton (id > 0) and antilepton.
  double llM = NaN, llPt = NaN, llY = NaN, cosCS = NaN, phiCS = NaN;
  // Non-QCD system: all final-state particles that are not jet inputs.
  double xM = NaN, xPt = NaN, xY = NaN;
  int nJets = 0;
  // Optional observables. Use exactly the same selected jets as in j1Pt.
  double llj1Pt = NaN, llj1Dphi = NaN, j3Pt = NaN, jetHt = 0.;
  int nJet20 = 0, nJet30 = 0, nJet50 = 0, nJet100 = 0;
  double j1Pt = NaN, j1Y = NaN, j1Phi = NaN, j1M = NaN;
  double j2Pt = NaN, j2Y = NaN, j2Phi = NaN, j2M = NaN;
  double tTM = NaN, tTPt = NaN, tTY = NaN, tPt = NaN, tbPt = NaN;
  double hPt = NaN, hY = NaN, hM = NaN;
  int nTop = 0, nAntiTop = 0, nHiggs = 0;
  double sumPtCheck = NaN;   // |sum pT| of all final-state particles
};

static const char* CSV_HEADER =
  "ievt,status,sh,isorh,ncol,nup,scalup,w_lhe,w_py,"
  "ll_m,ll_pt,ll_y,cos_cs,phi_cs,x_m,x_pt,x_y,"
  "nj,j1_pt,j1_y,j1_phi,j1_m,j2_pt,j2_y,j2_phi,j2_m,"
  "ntop,natop,tt_m,tt_pt,tt_y,t_pt,tbar_pt,nh,h_pt,h_y,h_m,sumpt";

static void collinsSoper(const Vec4& lm, const Vec4& lp, double eBeam,
  double& cosT, double& phi) {
  Vec4 q = lm + lp;
  double Q = q.mCalc(), qt = q.pT();
  if (!(Q > 0.)) { cosT = phi = NaN; return; }
  // cos(theta_CS), arXiv standard light-cone form, particle 1 = lepton.
  double p1p = (lm.e() + lm.pz()) / std::sqrt(2.), p1m = (lm.e() - lm.pz())
    / std::sqrt(2.);
  double p2p = (lp.e() + lp.pz()) / std::sqrt(2.), p2m = (lp.e() - lp.pz())
    / std::sqrt(2.);
  double sgn = (q.pz() >= 0.) ? 1. : -1.;
  cosT = sgn * 2. * (p1p * p2m - p1m * p2p) / (Q * std::sqrt(Q * Q + qt * qt));
  // phi_CS: in the pair rest frame, z bisects beam A and minus beam B,
  // x points along the pair transverse momentum, y = z x x; z and y are
  // reversed when the pair moves backwards.
  Vec4 a(0., 0., eBeam, eBeam), b(0., 0., -eBeam, eBeam), l = lm;
  a.bstback(q); b.bstback(q); l.bstback(q);
  auto unit = [](double x, double y, double z, double* u) {
    double n = std::sqrt(x * x + y * y + z * z);
    u[0] = x / n; u[1] = y / n; u[2] = z / n; };
  double ua[3], ub[3], z[3], x[3], y[3];
  unit(a.px(), a.py(), a.pz(), ua); unit(b.px(), b.py(), b.pz(), ub);
  unit(ua[0] - ub[0], ua[1] - ub[1], ua[2] - ub[2], z);
  if (qt > 1e-9) unit(-(ua[0] + ub[0]), -(ua[1] + ub[1]), -(ua[2] + ub[2]), x);
  else { x[0] = 1.; x[1] = 0.; x[2] = 0.; }
  y[0] = z[1] * x[2] - z[2] * x[1]; y[1] = z[2] * x[0] - z[0] * x[2];
  y[2] = z[0] * x[1] - z[1] * x[0];
  if (sgn < 0.) for (int i = 0; i < 3; ++i) { z[i] = -z[i]; y[i] = -y[i]; }
  double lx = l.px() * x[0] + l.py() * x[1] + l.pz() * x[2];
  double ly = l.px() * y[0] + l.py() * y[1] + l.pz() * y[2];
  phi = std::atan2(ly, lx);
  if (phi < 0.) phi += 2. * M_PI;
}

struct AnalysisConfig {
  double jetR = 0.4, jetPtMin = 10., jetYMax = 5.;
  bool jetDetails = false;
};

static bool isLepton(int id) { int a = std::abs(id); return a >= 11 && a <= 16; }

static Obs analyse(const Event& ev, const AnalysisConfig& cfg, double eBeam) {
  Obs o;
  std::vector<fjcore::PseudoJet> inputs;
  Vec4 xSys, sum;
  bool anyX = false;
  int iLm = -1, iLp = -1, iT = -1, iTb = -1, iH = -1;
  for (int i = 0; i < ev.size(); ++i) {
    const Particle& p = ev[i];
    if (!p.isFinal()) continue;
    sum += p.p();
    int id = p.id(), a = std::abs(id);
    // Jet inputs: coloured final-state partons (quarks, gluons, remnant
    // diquarks), excluding stable top quarks.
    if (p.colType() != 0 && a != 6) {
      inputs.push_back(fjcore::PseudoJet(p.px(), p.py(), p.pz(), p.e()));
      continue;
    }
    xSys += p.p(); anyX = true;
    if (isLepton(id)) {
      if (id > 0 && (iLm < 0 || p.pT() > ev[iLm].pT())) iLm = i;
      if (id < 0 && (iLp < 0 || p.pT() > ev[iLp].pT())) iLp = i;
    }
    if (id == 6) { ++o.nTop; if (iT < 0 || p.pT() > ev[iT].pT()) iT = i; }
    if (id == -6) { ++o.nAntiTop; if (iTb < 0 || p.pT() > ev[iTb].pT()) iTb = i; }
    if (id == 25) { ++o.nHiggs; if (iH < 0 || p.pT() > ev[iH].pT()) iH = i; }
  }
  o.sumPtCheck = sum.pT();
  if (anyX) { o.xM = xSys.mCalc(); o.xPt = xSys.pT();
    o.xY = (xSys.e() > std::fabs(xSys.pz())) ? xSys.rap() : NaN; }
  if (iLm >= 0 && iLp >= 0) {
    Vec4 q = ev[iLm].p() + ev[iLp].p();
    o.llM = q.mCalc(); o.llPt = q.pT(); o.llY = q.rap();
    collinsSoper(ev[iLm].p(), ev[iLp].p(), eBeam, o.cosCS, o.phiCS);
  }
  if (iT >= 0 && iTb >= 0) {
    Vec4 q = ev[iT].p() + ev[iTb].p();
    o.tTM = q.mCalc(); o.tTPt = q.pT(); o.tTY = q.rap();
  }
  if (iT >= 0) o.tPt = ev[iT].pT();
  if (iTb >= 0) o.tbPt = ev[iTb].pT();
  if (iH >= 0) { o.hPt = ev[iH].pT(); o.hY = ev[iH].y(); o.hM = ev[iH].m(); }
  if (!inputs.empty()) {
    fjcore::JetDefinition def(fjcore::antikt_algorithm, cfg.jetR);
    fjcore::ClusterSequence cs(inputs, def);
    std::vector<fjcore::PseudoJet> jets
      = fjcore::sorted_by_pt(cs.inclusive_jets(cfg.jetPtMin));
    std::vector<fjcore::PseudoJet> sel;
    for (const auto& j : jets)
      if (cfg.jetYMax <= 0. || std::fabs(j.rap()) < cfg.jetYMax) sel.push_back(j);
    o.nJets = int(sel.size());
    if (cfg.jetDetails) {
      for (const auto& j : sel) {
        o.jetHt += j.pt();
        o.nJet20 += (j.pt() > 20.);
        o.nJet30 += (j.pt() > 30.);
        o.nJet50 += (j.pt() > 50.);
        o.nJet100 += (j.pt() > 100.);
      }
      if (sel.size() >= 3) o.j3Pt = sel[2].pt();
      if (!sel.empty() && iLm >= 0 && iLp >= 0) {
        Vec4 q = ev[iLm].p() + ev[iLp].p();
        const auto& j = sel.front();
        o.llj1Pt = std::hypot(q.px() + j.px(), q.py() + j.py());
        if (q.pT() > 1e-9)
          o.llj1Dphi = std::atan2(std::fabs(q.px()*j.py() - q.py()*j.px()),
            q.px()*j.px() + q.py()*j.py());
      }
    }
    if (sel.size() > 0) { o.j1Pt = sel[0].pt(); o.j1Y = sel[0].rap();
      o.j1Phi = sel[0].phi(); o.j1M = sel[0].m(); }
    if (sel.size() > 1) { o.j2Pt = sel[1].pt(); o.j2Y = sel[1].rap();
      o.j2Phi = sel[1].phi(); o.j2M = sel[1].m(); }
  }
  return o;
}

//==========================================================================
// Command line.

static void usage(const char* exe) {
  std::cerr <<
  "Usage: " << exe << " --lhe FILE.lhe --out PREFIX [options]\n"
  "  --nevents N        shower the first N events (default: all)\n"
  "  --seed S           Pythia random seed, 1..900000000 (default 20261215)\n"
  "  --event-seeds      seed by LHE index for paired shower comparisons\n"
  "  --mode M           auto|nominal|delta|deltar (default auto, from the\n"
  "                     header); delta and deltar use identical settings\n"
  "  --n-born N         TimeShower:nPartonsInBorn (default: contract, or the\n"
  "                     unique coloured multiplicity of S events; -1 if npNLO)\n"
  "  --pdf P            PDF:pSet (default 13 = internal NNPDF2.3 QCD+QED LO,\n"
  "                     the MG7 fallback; LHAPDF6:<name> needs LHAPDF)\n"
  "  --stable LIST      comma-separated PDG ids made stable (default\n"
  "                     6,23,24,25; antiparticles follow)\n"
  "  --decay-mec on|off|auto  TimeShower:MEcorrections (default auto: off if\n"
  "                     the contract lists NLO-corrected decays, else on)\n"
  "  --jet-details      append dilepton + j1 recoil, azimuth, j3 pT, jet HT\n"
  "                     and counts above 20/30/50/100 GeV to each CSV row\n"
  "  --jet-r R          anti-kT radius (default 0.4)\n"
  "  --jet-ptmin X      jet pT threshold in GeV (default 10)\n"
  "  --jet-ymax Y       jet |rapidity| cut, <= 0 for none (default 5)\n"
  "  --max-errors N     abort after N failed events (default 10% of N+1)\n"
  "  --set 'K = V'      extra Pythia setting (repeatable); a change to a\n"
  "                     locked setting needs --allow-unsafe\n"
  "  --allow-unsafe     allow --set to override locked settings\n"
  "  --allow-shower-mismatch  run on events generated for another shower\n"
  "  --print N          list the first N showered events (default 0)\n"
  "Opt-in continuation options (default off; see local_emission/continuation):\n"
  "  --ceiling M        off|audit|clamp|veto. audit records every ISR/FSR\n"
  "                     emission of the hard system against the event ceiling\n"
  "                     (DR3 value, else SCALUP, else the process scale);\n"
  "                     clamp also lowers all start scales above it; veto\n"
  "                     also vetoes FSR emissions whose MG7-like resolution\n"
  "                     exceeds it. Writes <out>.ceiling.csv and per-class\n"
  "                     summary lines\n"
  "  --ceiling-factor F multiply each ceiling by F (tests only, default 1)\n"
  "  --h-global-recoil on|off  off showers H-tagged events (W, F) in a second\n"
  "                     instance with TimeShower:globalRecoil = off\n";
}

int main(int argc, char* argv[]) {
  std::string lhePath, out, mode = "auto", pdf = "13", decayMec = "auto";
  std::string stableList = "6,23,24,25";
  long nRequested = -1, maxErrors = -1;
  long seed = 20261215;
  bool eventSeeds = false;
  int nBornCli = -999, nPrint = 0;
  bool allowUnsafe = false, allowMismatch = false;
  std::string ceilingMode = "off";
  double ceilingFactor = 1.;
  bool hGlobalRecoil = true;
  AnalysisConfig acfg;
  std::vector<std::string> extra;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](void) -> std::string {
      if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n";
        std::exit(1); }
      return argv[++i]; };
    if (a == "--lhe") lhePath = next();
    else if (a == "--out") out = next();
    else if (a == "--nevents") nRequested = std::atol(next().c_str());
    else if (a == "--event-seeds") eventSeeds = true;
    else if (a == "--seed") seed = std::atol(next().c_str());
    else if (a == "--mode") mode = lower(next());
    else if (a == "--n-born") nBornCli = std::atoi(next().c_str());
    else if (a == "--pdf") pdf = next();
    else if (a == "--stable") stableList = next();
    else if (a == "--decay-mec") decayMec = lower(next());
    else if (a == "--jet-details") acfg.jetDetails = true;
    else if (a == "--jet-r") acfg.jetR = std::atof(next().c_str());
    else if (a == "--jet-ptmin") acfg.jetPtMin = std::atof(next().c_str());
    else if (a == "--jet-ymax") acfg.jetYMax = std::atof(next().c_str());
    else if (a == "--max-errors") maxErrors = std::atol(next().c_str());
    else if (a == "--set") extra.push_back(next());
    else if (a == "--allow-unsafe") allowUnsafe = true;
    else if (a == "--allow-shower-mismatch") allowMismatch = true;
    else if (a == "--print") nPrint = std::atoi(next().c_str());
    else if (a == "--ceiling") ceilingMode = lower(next());
    else if (a == "--ceiling-factor") ceilingFactor = std::atof(next().c_str());
    else if (a == "--h-global-recoil") {
      std::string v = next();
      if (!asBool(v, hGlobalRecoil)) { std::cerr << "Error: bad "
        "--h-global-recoil\n"; return 1; }
    }
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::cerr << "Unknown argument " << a << "\n"; usage(argv[0]);
      return 1; }
  }
  if (lhePath.empty() || out.empty()) { usage(argv[0]); return 1; }
  if (seed < 1 || seed > 900000000) {
    std::cerr << "Error: --seed must be in 1..900000000\n"; return 1; }
  if (mode != "auto" && mode != "nominal" && mode != "delta"
      && mode != "deltar") { std::cerr << "Error: bad --mode\n"; return 1; }
  if (ceilingMode != "off" && ceilingMode != "audit" && ceilingMode != "clamp"
      && ceilingMode != "veto")
    { std::cerr << "Error: bad --ceiling\n"; return 1; }
  if (acfg.jetDetails && !(acfg.jetPtMin > 0. && acfg.jetPtMin <= 20.)) {
    std::cerr << "Error: --jet-details requires 0 < --jet-ptmin <= 20 GeV\n";
    return 1;
  }
  if (!(ceilingFactor > 0.)) { std::cerr << "Error: bad --ceiling-factor\n";
    return 1; }
  const bool optIn = ceilingMode != "off" || !hGlobalRecoil;

  // ---- pre-scan ---------------------------------------------------------
  LheFile lhe;
  if (!scanLhe(lhePath, lhe)) return 1;
  long nFile = long(lhe.events.size());
  if (nFile == 0) { std::cerr << "Error: no events in " << lhePath << "\n";
    return 1; }
  long nShower = (nRequested > 0 && nRequested < nFile) ? nRequested : nFile;
  if (maxErrors < 0) maxErrors = nShower / 10 + 1;

  std::vector<std::string> notes;
  auto cval = [&](const std::string& k) -> std::string {
    auto it = lhe.contract.find(k);
    return it == lhe.contract.end() ? std::string() : it->second; };
  auto rval = [&](const std::string& k) -> std::string {
    auto it = lhe.runCard.find(k);
    return it == lhe.runCard.end() ? std::string() : it->second; };

  std::string shower = lhe.hasContract ? cval("parton_shower")
                                       : rval("parton_shower");
  if (!shower.empty() && lower(shower) != "pythia8") {
    if (!allowMismatch) {
      std::cerr << "Error: the events were generated for parton_shower = "
                << shower << ", not PYTHIA8 (use --allow-shower-mismatch "
                << "for a technical test only).\n";
      return 1;
    }
    notes.push_back("WARNING: events generated for " + shower
                    + "; MC counterterms do not match Pythia8.");
  }
  // Merged samples are out of scope.
  std::string ickkw = lhe.hasContract ? cval("ickkw") : rval("ickkw");
  if (!ickkw.empty() && std::atoi(ickkw.c_str()) == 3) {
    std::cerr << "Error: FxFx-merged samples (ickkw = 3) are not supported.\n";
    return 1;
  }

  // Matching mode from the header.
  bool hdrDelta = false, hdrDeltar = false;
  {
    bool b = false;
    if (asBool(cval("mcatnlo_delta"), b) && b) hdrDelta = true;
    else if (!lhe.hasContract && asBool(rval("mcatnlo_delta"), b) && b)
      hdrDelta = true;
    // Delta_r: integer deltar_mode (0 off, 1 closure, 2 transfer) when
    // present; otherwise any true flag whose name contains "deltar".
    std::string dm = !cval("deltar_mode").empty() ? cval("deltar_mode")
                                                  : rval("deltar_mode");
    if (!dm.empty()) hdrDeltar = std::atoi(dm.c_str()) != 0;
    else {
      for (const auto& kv : lhe.contract)
        if (kv.first.find("deltar") != std::string::npos
            && asBool(kv.second, b) && b) hdrDeltar = true;
      for (const auto& kv : lhe.runCard)
        if (kv.first.find("deltar") != std::string::npos
            && asBool(kv.second, b) && b) hdrDeltar = true;
    }
  }
  std::string deltarInfo;
  for (const auto* m : {&lhe.contract, &lhe.runCard})
    for (const auto& kv : *m)
      if (kv.first.find("deltar") != std::string::npos
          || kv.first == "mcatnlo_delta")
        deltarInfo += " " + kv.first + "=" + kv.second;
  std::string hdrMode = hdrDeltar ? "deltar" : (hdrDelta ? "delta" : "nominal");
  std::string runMode = (mode == "auto") ? hdrMode : mode;
  if (mode != "auto" && runMode != hdrMode)
    notes.push_back("WARNING: --mode " + runMode + " differs from the header ("
                    + hdrMode + ").");
  bool deltaScales = (runMode == "delta" || runMode == "deltar");

  // Born coloured multiplicity and S/H information.
  long nS = 0, nH = 0, nUntagged = 0, nNpnlo = 0, nScales = 0;
  std::set<int> bornCol;
  for (const auto& e : lhe.events) {
    if (e.isorh == 1) { ++nS; bornCol.insert(e.nColProd); }
    else if (e.isorh == 2) ++nH;
    else ++nUntagged;
    if (e.npnlo >= 0) ++nNpnlo;
    if (e.hasScales) ++nScales;
  }
  int nBorn = -1;
  std::string nBornOrigin;
  if (nBornCli != -999) { nBorn = nBornCli; nBornOrigin = "command line"; }
  else if (nNpnlo == nFile) { nBorn = -1; nBornOrigin = "npNLO attributes"; }
  else if (lhe.hasContract && !cval("born_coloured_partons").empty()
           && std::atoi(cval("born_coloured_partons").c_str()) >= 0) {
    nBorn = std::atoi(cval("born_coloured_partons").c_str());
    nBornOrigin = "MCatNLOMatching contract";
  } else if (bornCol.size() == 1) {
    nBorn = *bornCol.begin(); nBornOrigin = "scan of the S events";
  } else {
    std::cerr << "Error: cannot determine the Born coloured multiplicity "
              << "(S-event multiplicities: " << bornCol.size()
              << " distinct values); pass --n-born.\n";
    return 1;
  }
  if (deltaScales && nScales == 0)
    notes.push_back("WARNING: Delta settings but no <scales> tags in the file.");
  if (nUntagged > 0)
    notes.push_back("WARNING: " + std::to_string(nUntagged)
      + " events without #aMCatNLO tag; their S/H label uses the coloured "
        "multiplicity.");

  // NLO-corrected decays (contract): decay MECs off.
  std::string nloDecays = cval("nlo_resonance_decays");
  bool decaysAtNlo = !nloDecays.empty() && lower(nloDecays) != "none";
  bool mecOn;
  if (decayMec == "on") mecOn = true;
  else if (decayMec == "off") mecOn = false;
  else mecOn = !decaysAtNlo;
  if (decayMec == "on" && decaysAtNlo)
    notes.push_back("WARNING: decay MECs on although decays of "
                    + nloDecays + " are NLO-corrected.");

  // ---- settings ----------------------------------------------------------
  std::vector<Setting> locked;
  auto lock = [&](const std::string& k, const std::string& v,
                  const std::string& o) { locked.push_back({k, v, o}); };
  const std::string mg = "MG7 mcatnlo_shower.py";
  const std::string val = "validation configuration";
  // Run control / beams.
  lock("Beams:frameType", "5", "external LHEF reader");
  lock("Check:epTolErr", "0.001", mg);
  lock("Next:numberCount", "0", val);
  lock("Next:numberShowEvent", std::to_string(nPrint), val);
  lock("Next:numberShowLHA", "0", val);
  lock("Next:numberShowProcess", "0", val);
  lock("Next:numberShowInfo", "0", val);
  lock("Init:showChangedParticleData", "off", mg);
  lock("PartonLevel:FSR", "on", mg);
  lock("PartonLevel:ISR", "on", mg);
  if (lhe.idA == 11 || lhe.idA == -11 || lhe.idB == 11 || lhe.idB == -11
      || lower(rval("lpp1")) == "0" || lower(rval("lpp2")) == "0")
    lock("PDF:lepton", "off", mg + " (pointlike lepton beams)");
  // Matching: scales and recoil.
  lock("PartonShowers:model", "1", mg);
  lock("TimeShower:pTmaxMatch", "1", mg);
  lock("SpaceShower:pTmaxMatch", "1", mg);
  lock("TimeShower:pTmaxFudge", "1.0", mg);
  lock("SpaceShower:pTmaxFudge", "1.0", mg);
  lock("TimeShower:globalRecoil", "on", mg);
  lock("TimeShower:nMaxGlobalRecoil", "1", mg);
  lock("TimeShower:globalRecoilMode", "2", mg);
  lock("TimeShower:nMaxGlobalBranch", "1", mg);
  lock("TimeShower:nPartonsInBorn", std::to_string(nBorn), mg + ", from "
       + nBornOrigin);
  lock("TimeShower:limitPTmaxGlobal", "on", mg);
  lock("TimeShower:dampenBeamRecoil", "off", mg);
  lock("TimeShower:weightGluonToQuark", "1", mg);
  lock("TimeShower:recoilDeadCone", "on", mg);
  lock("SpaceShower:rapidityOrder", "off", mg);
  lock("SpaceShower:dipoleRecoil", "off", mg);
  if (deltaScales) {
    lock("Beams:setProductionScalesFromLHEF", "on", mg + " (Delta)");
    lock("Beams:setDipoleShowerStartingScalesFromLHEF", "on", mg + " (Delta)");
  } else {
    lock("Beams:setProductionScalesFromLHEF", "off", mg);
  }
  // Matrix-element corrections.
  lock("SpaceShower:MEcorrections", "off", mg);
  lock("TimeShower:MEextended", "off", mg);
  lock("TimeShower:MEcorrections", mecOn ? "on" : "off",
       mg + (decayMec == "auto" ? " (auto)" : " (--decay-mec)"));
  lock("TimeShower:MEafterFirst", "off", mg + " shower-card default");
  // QED off.
  for (const char* k : {"TimeShower:QEDshowerByQ", "TimeShower:QEDshowerByL",
       "TimeShower:QEDshowerByOther", "TimeShower:QEDshowerByGamma",
       "SpaceShower:QEDshowerByQ", "SpaceShower:QEDshowerByL"})
    lock(k, "off", val + ": no QED");
  lock("TimeShower:mMaxGamma", cval("pythia8_mmaxgamma").empty() ? "10."
       : cval("pythia8_mmaxgamma"), mg);
  lock("JetMatching:doFxFx", "off", mg + " (unmerged)");
  // Couplings, as the MG7 defaults.
  for (const char* sh : {"TimeShower", "SpaceShower"}) {
    lock(std::string(sh) + ":alphaSvalue", "0.118", mg);
    lock(std::string(sh) + ":alphaSorder", "1", mg);
    lock(std::string(sh) + ":alphaSuseCMW", "off", mg);
    lock(std::string(sh) + ":alphaEMorder", "0", mg);
  }
  lock("PDF:pSet", pdf, pdf == "13" ? mg + " (internal-PDF fallback)"
       : "--pdf");
  // Masses: shower mass shells of the events and the heavy masses/widths.
  for (const auto& kv : lhe.mcMasses) {
    if (kv.first == 21) continue;
    lock(std::to_string(kv.first) + ":m0", fmt(kv.second),
         mg + " (<MonteCarloMasses>)");
  }
  for (int pdg : {6, 23, 24, 25}) {
    if (lhe.paramMass.count(pdg))
      lock(std::to_string(pdg) + ":m0", fmt(lhe.paramMass[pdg]),
           mg + " (param card)");
    if (lhe.paramWidth.count(pdg))
      locked.push_back({std::to_string(pdg) + ":mWidth",
        fmt(lhe.paramWidth[pdg]), mg + " (param card; free there, Pythia may "
        "recompute it at init, not verified)", false});
  }
  if (lhe.mcMasses.empty())
    notes.push_back("WARNING: no <MonteCarloMasses> block; Pythia default "
                    "masses are used for light partons and leptons.");
  // Non-perturbative and decays.
  lock("PartonLevel:MPI", "off", val);
  lock("BeamRemnants:primordialKT", "off", val);
  lock("HadronLevel:all", "off", val + ": no hadronisation, no hadron/tau "
       "decays");
  {
    std::istringstream ss(stableList);
    std::string t;
    while (std::getline(ss, t, ','))
      if (!trim(t).empty())
        lock(std::to_string(std::abs(std::atoi(trim(t).c_str())))
             + ":mayDecay", "off", val + ": stable heavy particle");
  }
  // Random numbers.
  lock("Random:setSeed", "on", val);
  lock("Random:seed", std::to_string(seed), "--seed");

  // ---- Pythia ------------------------------------------------------------
  Pythia pythia("", false);
  bool ok = true;
  for (const auto& s : locked)
    if (!pythia.readString(s.key + " = " + s.value)) {
      std::cerr << "Error: Pythia rejected " << s.key << " = " << s.value
                << "\n"; ok = false; }
  std::vector<std::string> overrides;
  for (const auto& e : extra) {
    std::string key = lower(trim(e.substr(0, e.find('='))));
    for (const auto& s : locked)
      if (lower(s.key) == key) {
        if (!allowUnsafe) {
          std::cerr << "Error: --set " << e << " changes the locked setting "
                    << s.key << " (use --allow-unsafe).\n";
          return 1;
        }
        overrides.push_back(s.key);
        notes.push_back("UNSAFE: --set " + e + " overrides a locked setting.");
      }
    if (!pythia.readString(e)) { std::cerr << "Error: Pythia rejected " << e
      << "\n"; ok = false; }
  }
  if (!ok) return 1;

  auto reader = std::make_shared<CountingLHEF>(const_cast<Info*>(&pythia.info), lhePath.c_str(),
    deltaScales, nShower);
  pythia.setLHAupPtr(reader);
  // Opt-in: S/H split and ceiling hooks. Nothing here runs by default.
  std::vector<char> keepS, keepH;
  std::shared_ptr<CeilingHooks> hooks, hooksH;
  if (!hGlobalRecoil) {
    keepS.assign(nShower, 0);
    keepH.assign(nShower, 0);
    for (long i = 0; i < nShower; ++i)
      (lhe.events[i].isorh == 2 ? keepH : keepS)[i] = 1;
    reader->keepOnly(&keepS);
  }
  if (ceilingMode != "off") {
    hooks = std::make_shared<CeilingHooks>(ceilingMode != "audit",
      ceilingMode == "veto",
      ceilingFactor, lhe.events, reader.get());
    pythia.setUserHooksPtr(hooks);
  }
  if (!pythia.init()) { std::cerr << "Error: Pythia init failed\n"; return 1; }

  // Verify the locked settings after init.
  std::ostringstream verify;
  int nMismatch = 0;
  for (const auto& s : locked) {
    std::string actual;
    bool good = checkSetting(pythia, s.key, s.value, actual) || !s.verify;
    bool over = std::find(overrides.begin(), overrides.end(), s.key)
      != overrides.end();
    if (!good && !over) ++nMismatch;
    verify << "  " << std::left << std::setw(46) << (s.key + " = " + s.value)
           << (!s.verify ? " set " : good ? " ok "
               : (over ? " OVERRIDDEN " : " MISMATCH "))
           << "(" << actual << ")  ! " << s.origin << "\n";
  }
  if (nMismatch > 0) {
    std::cerr << verify.str() << "Error: " << nMismatch
              << " locked settings differ after init.\n";
    return 3;
  }

  // Opt-in (--h-global-recoil off): H-tagged events are showered by a
  // second instance with identical settings except globalRecoil = off
  // (and an offset seed). globalRecoil is read at init only.
  std::unique_ptr<Pythia> pythiaH;
  std::shared_ptr<CountingLHEF> readerH;
  std::ostringstream verifyH;
  const long seedH = 1 + (seed - 1 + 450000000L) % 900000000L;
  if (!hGlobalRecoil) {
    pythiaH.reset(new Pythia("", false));
    std::vector<Setting> lockedH;
    for (Setting s : locked) {
      if (s.key == "TimeShower:globalRecoil") {
        s.value = "off"; s.origin = "H events, --h-global-recoil off"; }
      if (s.key == "Random:seed") {
        s.value = std::to_string(seedH); s.origin = "H events, offset seed"; }
      lockedH.push_back(s);
    }
    bool okH = true;
    for (const auto& s : lockedH)
      if (!pythiaH->readString(s.key + " = " + s.value)) okH = false;
    for (const auto& e : extra)
      if (!pythiaH->readString(e)) okH = false;
    if (!okH) { std::cerr << "Error: H instance rejected a setting\n";
      return 1; }
    readerH = std::make_shared<CountingLHEF>(
      const_cast<Info*>(&pythiaH->info), lhePath.c_str(), deltaScales,
      nShower);
    readerH->keepOnly(&keepH);
    pythiaH->setLHAupPtr(readerH);
    if (ceilingMode != "off") {
      hooksH = std::make_shared<CeilingHooks>(ceilingMode != "audit",
        ceilingMode == "veto",
        ceilingFactor, lhe.events, readerH.get());
      pythiaH->setUserHooksPtr(hooksH);
    }
    if (!pythiaH->init()) { std::cerr << "Error: H instance init failed\n";
      return 1; }
    int nMismatchH = 0;
    for (const auto& s : lockedH) {
      std::string actual;
      bool good = checkSetting(*pythiaH, s.key, s.value, actual) || !s.verify;
      bool over = std::find(overrides.begin(), overrides.end(), s.key)
        != overrides.end();
      if (!good && !over) ++nMismatchH;
      if (!good || s.origin.compare(0, 8, "H events") == 0)
        verifyH << "  " << std::left << std::setw(46)
                << (s.key + " = " + s.value)
                << (good ? " ok " : (over ? " OVERRIDDEN " : " MISMATCH "))
                << "(" << actual << ")  ! " << s.origin << "\n";
    }
    if (nMismatchH > 0) {
      std::cerr << verifyH.str() << "Error: " << nMismatchH
                << " locked settings of the H instance differ after init.\n";
      return 3;
    }
  }

  // ---- event loop --------------------------------------------------------
  std::ofstream csv((out + ".csv").c_str());
  if (!csv) { std::cerr << "Error: cannot write " << out << ".csv\n"; return 1; }
  csv << CSV_HEADER;
  if (acfg.jetDetails)
    csv << ",llj1_pt,llj1_dphi,j3_pt,jet_ht,nj20,nj30,nj50,nj100";
  csv << "\n";
  double eBeam = std::max(1., 0.5 * (lhe.eA + lhe.eB));

  long nOk = 0, nFailed = 0, nLost = 0, nSignMismatch = 0, nNonFinite = 0;
  double sumW = 0., sumW2 = 0., sumWok = 0., sumW2ok = 0.;
  double sumWS = 0., sumWH = 0.;
  long nSok = 0, nHok = 0, nNegOk = 0;
  int status = 0;
  long done = 0;

  auto shLabel = [&](const LheEvent& e) -> std::string {
    if (e.isorh == 1) return "S";
    if (e.isorh == 2) return "H";
    if (nBorn >= 0 && e.nColProd == nBorn) return "S?";
    if (nBorn >= 0 && e.nColProd == nBorn + 1) return "H?";
    return "?";
  };
  auto writeRow = [&](long i, int st, double wpy, const Obs* o) {
    const LheEvent& e = lhe.events[i];
    csv << i << "," << st << "," << shLabel(e) << "," << e.isorh << ","
        << e.nColProd << "," << e.nup << "," << fmt(e.scalup) << ","
        << fmt(e.weight) << "," << fmt(wpy);
    if (!o) {
      Obs empty;
      o = &empty;
      csv << "," << "nan,nan,nan,nan,nan,nan,nan,nan,0,"
          << "nan,nan,nan,nan,nan,nan,nan,nan,0,0,nan,nan,nan,nan,nan,0,"
          << "nan,nan,nan,nan";
      if (acfg.jetDetails) csv << ",nan,nan,nan,nan,0,0,0,0";
      csv << "\n";
      return;
    }
    csv << "," << fmt(o->llM) << "," << fmt(o->llPt) << "," << fmt(o->llY)
        << "," << fmt(o->cosCS) << "," << fmt(o->phiCS) << "," << fmt(o->xM)
        << "," << fmt(o->xPt) << "," << fmt(o->xY) << "," << o->nJets << ","
        << fmt(o->j1Pt) << "," << fmt(o->j1Y) << "," << fmt(o->j1Phi) << ","
        << fmt(o->j1M) << "," << fmt(o->j2Pt) << "," << fmt(o->j2Y) << ","
        << fmt(o->j2Phi) << "," << fmt(o->j2M) << "," << o->nTop << ","
        << o->nAntiTop << "," << fmt(o->tTM) << "," << fmt(o->tTPt) << ","
        << fmt(o->tTY) << "," << fmt(o->tPt) << "," << fmt(o->tbPt) << ","
        << o->nHiggs << "," << fmt(o->hPt) << "," << fmt(o->hY) << ","
        << fmt(o->hM) << "," << fmt(o->sumPtCheck);
    if (acfg.jetDetails)
      csv << "," << fmt(o->llj1Pt) << "," << fmt(o->llj1Dphi) << ","
          << fmt(o->j3Pt) << "," << fmt(o->jetHt) << "," << o->nJet20 << ","
          << o->nJet30 << "," << o->nJet50 << "," << o->nJet100;
    csv << "\n";
  };

  // Status codes: 0 ok; 1 Pythia failed on this event; 2 skipped by Pythia
  // inside a later next() call; 4 ok but Pythia weight sign differs from
  // the LHE weight; 8 ok but non-finite observable or momentum imbalance.

  // ---- opt-in event loop (--ceiling, --h-global-recoil off) -------------
  // Same rows, status codes and sums as the default loop below, which it
  // replaces. With two instances each reader skips the other class; rows
  // are still written in file order.
  std::map<std::string, ClassCount> perClass;
  std::ofstream ceilCsv;
  if (optIn) {
    if (ceilingMode != "off") {
      ceilCsv.open((out + ".ceiling.csv").c_str());
      if (!ceilCsv) { std::cerr << "Error: cannot write " << out
        << ".ceiling.csv\n"; return 1; }
      ceilCsv << "ievt,status,cls,inst,q,q_src,scalup,scale_in,scale_out,"
        "n_clamp,excess,n_nonpos,heavy1,heavy2,tries,n_msg,n_isr,n_fsr,"
        "n_other,t1,kind1,global1,tmax,tmax_over_q,n_viol,n_forced,n_global,"
        "n_conv,isr_ptkin_over_q,isr_a,isr_b,forced1_a,forced1_b,"
        "fsr_kt_over_q,n_veto\n";
    }
    struct Pending { int st = 0; double wpy = 0.; bool has = false; Obs o;
      std::string crow; };
    std::map<long, Pending> pend;
    std::vector<char> handled(nShower, 0);
    long flushed = 0;
    auto flush = [&](bool all) {
      while (!pend.empty() && (all || pend.begin()->first == flushed)) {
        auto it = pend.begin();
        writeRow(it->first, it->second.st, it->second.wpy,
                 it->second.has ? &it->second.o : nullptr);
        if (ceilCsv.is_open()) ceilCsv << it->second.crow;
        flushed = it->first + 1;
        pend.erase(it);
      }
    };
    auto messages = [](const Pythia& p) {
      std::map<std::string, int> m;
      for (auto it = p.logger.begin(); it != p.logger.end(); ++it)
        m[it->first] = it->second;
      return m;
    };
    const char* src[] = {"none", "dr3", "scalup", "process"};
    for (long i = 0; i < nShower && status == 0; ++i) {
      if (handled[i]) continue;
      bool useH = pythiaH && lhe.events[i].isorh == 2;
      Pythia& py = useH ? *pythiaH : pythia;
      CountingLHEF& rd = useH ? *readerH : *reader;
      const CeilingHooks* hk = useH ? hooksH.get() : hooks.get();
      const std::vector<char>& keep = useH ? keepH : keepS;
      long pos0 = rd.nRead();
      if (eventSeeds)
        py.rndm.init(1 + (seed - 1 + 104729LL * i) % 900000000);
      std::map<std::string, int> msg0 = messages(py);
      bool good = py.next();
      long pos1 = rd.nRead();
      long tries = py.info.getCounter(14);
      std::vector<long> got;
      for (long k = pos0; k < pos1; ++k)
        if (keep.empty() || keep[k]) got.push_back(k);
      if (got.empty()) got.push_back(i);
      long nMsg = 0;
      std::map<std::string, int> msg1 = messages(py);
      std::map<std::string, long> dMsg;
      for (const auto& kv : msg1) {
        long d = kv.second - (msg0.count(kv.first) ? msg0[kv.first] : 0);
        if (d != 0) { dMsg[kv.first] = d; nMsg += d; }
      }
      for (size_t g = 0; g < got.size(); ++g) {
        long k = got[g];
        if (k >= nShower || handled[k]) continue;
        handled[k] = 1;
        const LheEvent& e = lhe.events[k];
        std::string cls = eventClass(e);
        ClassCount& cc = perClass[cls];
        ++cc.n; cc.sumW += e.weight;
        bool last = (g + 1 == got.size());
        bool showered = good && last;
        Pending r;
        sumW += e.weight; sumW2 += e.weight * e.weight;
        if (!showered) {
          r.st = good ? 2 : 1;
          if (good) { ++nLost; ++cc.lost; } else { ++nFailed; ++cc.failed; }
        } else {
          r.wpy = py.info.weight();
          r.o = analyse(py.event, acfg, eBeam);
          r.has = true;
          if ((r.wpy > 0.) != (e.weight > 0.)) { r.st |= 4; ++nSignMismatch; }
          double vals[] = {r.o.xM, r.o.xPt, r.o.sumPtCheck};
          bool finite = true;
          for (double v : vals) if (!std::isnan(v) && !std::isfinite(v))
            finite = false;
          if (!finite || r.o.sumPtCheck > 1e-3 * std::max(1., e.scalup)) {
            r.st |= 8; ++nNonFinite; }
          ++nOk; ++cc.ok;
          sumWok += e.weight; sumW2ok += e.weight * e.weight;
          if (e.weight < 0.) ++nNegOk;
          if (e.isorh == 1) { ++nSok; sumWS += e.weight; }
          if (e.isorh == 2) { ++nHok; sumWH += e.weight; }
        }
        if (last) {
          cc.tries += tries;
          if (tries > 1) ++cc.retried;
          for (const auto& kv : dMsg) cc.messages[kv.first] += kv.second;
        }
        if (hk) {
          const CeilingEvent& c = hk->record();
          std::ostringstream os;
          os << k << "," << r.st << "," << cls << "," << (useH ? "H" : "S");
          if (c.index == k && last) {
            os << "," << fmt(c.q) << "," << src[c.src] << "," << fmt(e.scalup)
               << "," << fmt(c.scaleIn) << "," << fmt(c.scaleOut) << ","
               << c.nClamp << "," << fmt(c.excess) << "," << c.nNonPositive
               << "," << c.heavy[0] << "," << c.heavy[1] << "," << tries
               << "," << nMsg << "," << c.nIsr << "," << c.nFsr << ","
               << c.nOther << "," << fmt(c.t1) << "," << c.kind1 << ","
               << c.global1 << "," << fmt(c.tmax) << "," << fmt(c.tmax / c.q)
               << "," << c.nViol << "," << c.nForced << "," << c.nGlobal << ","
               << c.nConv << "," << fmt(c.isrKinMax / c.q) << ","
               << c.nIsrSide[0] << "," << c.nIsrSide[1] << ","
               << c.forced1Side[0] << "," << c.forced1Side[1] << ","
               << fmt(c.fsrKtMax / c.q) << "," << c.nVeto << "\n";
            if (showered) {
              if (c.nIsr + c.nFsr == 0) ++cc.empty;
              if (c.nViol > 0) ++cc.viol;
              cc.violEmissions += c.nViol;
              if (c.excess > CEIL_TOL) ++cc.clamped;
              else if (c.excess > 0.) ++cc.rounding;
              cc.nIsr += c.nIsr; cc.nFsr += c.nFsr; cc.forced += c.nForced;
              cc.global += c.nGlobal; cc.conv += c.nConv; cc.vetoed += c.nVeto;
              if (c.global1 >= 0) ++cc.firstFsr;
              if (c.global1 == 1) ++cc.globalFirst;
              for (int sd = 0; sd < 2; ++sd) {
                if (c.heavy[sd] % 10 == 3) {
                  ++cc.frozen; cc.frozenIsr += c.nIsrSide[sd]; }
                if (c.heavy[sd] % 10 == 2) {
                  ++cc.compressed;
                  if (c.nIsrSide[sd] > 0) ++cc.compressedIsr;
                  if (c.forced1Side[sd] == 1) ++cc.compressedForced1;
                }
              }
              cc.isrKt = std::max(cc.isrKt, c.isrKinMax / c.q);
              cc.fsrKt = std::max(cc.fsrKt, c.fsrKtMax / c.q);
              if (c.nNonPositive > 0) ++cc.nonPositive;
              cc.tmaxRatio = std::max(cc.tmaxRatio, c.tmax / c.q);
              cc.excess = std::max(cc.excess, c.excess);
            }
          } else {
            os << ",nan,none," << fmt(e.scalup)
               << ",nan,nan,0,nan,0,0,0,0,0,0,0,0,nan,0,-1,nan,nan,0,0,0,0,nan,"
               "0,0,-1,-1,nan,0\n";
          }
          r.crow = os.str();
        }
        pend[k] = r;
      }
      if (!handled[i]) {
        std::cerr << "Error: event " << i << " was not read by its instance\n";
        status = 2;
      }
      done = std::max(done, got.back() + 1);
      flush(false);
      if (!good && nFailed > maxErrors) {
        std::cerr << "Error: too many failed events (" << nFailed << ")\n";
        status = 2;
      }
    }
    flush(true);
    goto optin_loop_done;
  }
  while (reader->nRead() < nShower) {
    long before = reader->nRead();
    // Keep trials for subsequent events aligned after a changed start
    // scale. The stride is coprime to the size of the seed interval.
    if (eventSeeds)
      pythia.rndm.init(1 + (seed - 1 + 104729LL * before) % 900000000);
    bool good = pythia.next();
    long after = reader->nRead();
    if (!good) {
      for (long i = before; i < after; ++i) { writeRow(i, 1, 0., nullptr);
        ++nFailed; sumW += lhe.events[i].weight;
        sumW2 += lhe.events[i].weight * lhe.events[i].weight; }
      done = after;
      if (pythia.info.atEndOfFile() || after >= nShower) break;
      if (nFailed > maxErrors) {
        std::cerr << "Error: too many failed events (" << nFailed << ")\n";
        status = 2; break;
      }
      continue;
    }
    for (long i = before; i < after - 1; ++i) { writeRow(i, 2, 0., nullptr);
      ++nLost; sumW += lhe.events[i].weight;
      sumW2 += lhe.events[i].weight * lhe.events[i].weight; }
    long i = after - 1;
    const LheEvent& e = lhe.events[i];
    double wpy = pythia.info.weight();
    Obs o = analyse(pythia.event, acfg, eBeam);
    int st = 0;
    if ((wpy > 0.) != (e.weight > 0.)) { st |= 4; ++nSignMismatch; }
    double vals[] = {o.xM, o.xPt, o.sumPtCheck};
    bool finite = true;
    for (double v : vals) if (!std::isnan(v) && !std::isfinite(v)) finite = false;
    if (!finite || o.sumPtCheck > 1e-3 * std::max(1., e.scalup)) {
      st |= 8; ++nNonFinite; }
    writeRow(i, st, wpy, &o);
    ++nOk; done = after;
    sumW += e.weight; sumW2 += e.weight * e.weight;
    sumWok += e.weight; sumW2ok += e.weight * e.weight;
    if (e.weight < 0.) ++nNegOk;
    if (e.isorh == 1) { ++nSok; sumWS += e.weight; }
    if (e.isorh == 2) { ++nHok; sumWH += e.weight; }
  }
optin_loop_done:
  long nRead = std::max(done, reader->nRead());
  csv.close();
  if (ceilCsv.is_open()) ceilCsv.close();
  pythia.stat();
  if (pythiaH) pythiaH->stat();

  // ---- summary -----------------------------------------------------------
  std::string norm = lower(rval("event_norm"));
  if (norm.empty()) norm = "average";
  double factor = (norm == "sum") ? double(nFile) / double(std::max(1L, nRead))
                                  : 1. / double(std::max(1L, nRead));
  double sigma = sumWok * factor;
  double sigmaErr = std::sqrt(std::max(0., sumW2ok * factor * factor
    - sigma * sigma / double(std::max(1L, nRead))));
  double sigmaLhe = sumW * factor;

  std::ofstream sum((out + ".summary.txt").c_str());
  sum << std::setprecision(10);
  sum << "# " << DRIVER_VERSION << " -- validation shower summary\n"
      << "lhe_file = " << lhePath << "\n"
      << "lhe_bytes = " << lhe.bytes << "\n"
      << "lhe_fnv1a64 = " << std::hex << lhe.fnv << std::dec << "\n"
      << "pythia_version = " << std::fixed << std::setprecision(3)
      << pythia.parm("Pythia:versionNumber") << std::defaultfloat
      << std::setprecision(10) << "\n"
      << "fjcore_version = " << fjcore::fastjet_version_string() << "\n"
      << "mode_requested = " << mode << "\n"
      << "mode_header = " << hdrMode << "\n"
      << "mode_used = " << runMode << "\n"
      << "header_delta_flags =" << deltarInfo << "\n"
      << "contract_present = " << (lhe.hasContract ? "T" : "F") << "\n"
      << "parton_shower_header = " << shower << "\n"
      << "event_norm = " << norm << "\n"
      << "idwtup = " << lhe.idwtup << "\n"
      << "beams = " << lhe.idA << " " << lhe.idB << " " << lhe.eA << " "
      << lhe.eB << "\n"
      << "init_xsec_pb = " << lhe.xsecInit << "\n"
      << "n_born_coloured = " << nBorn << "  # " << nBornOrigin << "\n"
      << "seed = " << seed << "\n"
      << "jets = anti-kT R=" << acfg.jetR << " pTmin=" << acfg.jetPtMin
      << " |y|<" << (acfg.jetYMax > 0 ? fmt(acfg.jetYMax) : "inf") << "\n"
      << "event_seeds = " << (eventSeeds ? "on" : "off") << "\n"
      << "events_in_file = " << nFile << "  (S=" << nS << " H=" << nH
      << " untagged=" << nUntagged << " with_scales=" << nScales
      << " with_npNLO=" << nNpnlo << ")\n"
      << "events_requested = " << nShower << "\n"
      << "events_read = " << nRead << "\n"
      << "events_ok = " << nOk << "  (S=" << nSok << " H=" << nHok
      << " negative=" << nNegOk << ")\n"
      << "events_failed = " << nFailed << "\n"
      << "events_skipped_by_pythia = " << nLost << "\n"
      << "events_weight_sign_mismatch = " << nSignMismatch << "\n"
      << "events_bad_observables = " << nNonFinite << "\n"
      << "exit_status = " << status << "\n"
      << "norm_factor = " << factor << "\n"
      << "sigma_lhe_read_pb = " << sigmaLhe << "\n"
      << "sigma_showered_pb = " << sigma << " +- " << sigmaErr << "\n"
      << "sigma_S_pb = " << sumWS * factor << "\n"
      << "sigma_H_pb = " << sumWH * factor << "\n";
  for (const auto& n : notes) sum << "note: " << n << "\n";
  sum << "extra_settings:\n";
  for (const auto& e : extra) sum << "  " << e << "\n";
  sum << "locked_settings (" << locked.size() << ", verified after init):\n"
      << verify.str();
  long nViolTotal = 0, nAboveTotal = 0;
  if (optIn) {
    sum << "optin_ceiling = " << ceilingMode << "\n"
        << "optin_ceiling_factor = " << ceilingFactor << "\n"
        << "optin_h_global_recoil = " << (hGlobalRecoil ? "on" : "off") << "\n";
    if (pythiaH)
      sum << "optin_h_instance_seed = " << seedH << "\n"
          << "optin_h_instance_settings (changed or mismatched, verified "
             "after init):\n" << verifyH.str();
    for (const auto& kv : perClass) {
      const ClassCount& c = kv.second;
      nViolTotal += c.viol;
      nAboveTotal += c.clamped;
      sum << "optin_class " << kv.first << " n=" << c.n << " ok=" << c.ok
          << " failed=" << c.failed << " lost=" << c.lost << " sum_w="
          << c.sumW << " retried=" << c.retried << " tries=" << c.tries;
      if (ceilingMode != "off")
        sum << " empty=" << c.empty << " violating_events=" << c.viol
            << " violating_emissions=" << c.violEmissions
            << " max_tmax_over_q=" << c.tmaxRatio
            << " start_above_q_events=" << c.clamped
            << " start_rounding_events=" << c.rounding
            << " max_start_excess=" << c.excess
            << " nonpositive_scale_events=" << c.nonPositive
            << " isr=" << c.nIsr << " fsr=" << c.nFsr
            << " forced_heavy=" << c.forced << " conversions=" << c.conv
            << " global_recoil_fsr=" << c.global
            << " first_fsr=" << c.firstFsr
            << " first_fsr_global=" << c.globalFirst
            << " heavy_legs_frozen=" << c.frozen
            << " frozen_leg_isr=" << c.frozenIsr
            << " heavy_legs_compressed=" << c.compressed
            << " compressed_with_isr=" << c.compressedIsr
            << " compressed_first_forced=" << c.compressedForced1
            << " max_isr_ptkin_over_q=" << c.isrKt
            << " max_fsr_mgkt_over_q=" << c.fsrKt
            << " fsr_vetoed=" << c.vetoed;
      sum << "\n";
      for (const auto& m : c.messages)
        sum << "optin_message " << kv.first << " " << m.second << " "
            << m.first << "\n";
    }
  }
  sum.close();

  for (const auto& n : notes) std::cerr << n << "\n";
  std::cout << "DELTAR_SHOWER_SUMMARY mode=" << runMode << " read=" << nRead
            << " ok=" << nOk << " failed=" << nFailed << " skipped=" << nLost
            << " sigma=" << sigma << " +- " << sigmaErr << " pb"
            << " csv=" << out << ".csv" << std::endl;
  if (optIn)
    std::cout << "DELTAR_CEILING_SUMMARY ceiling=" << ceilingMode
              << " h_global_recoil=" << (hGlobalRecoil ? "on" : "off")
              << " violating_events=" << nViolTotal
              << " start_above_q_events=" << nAboveTotal << std::endl;
  return status;
}
