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
    if (nRead_ >= limit_) return false;
    if (!LHAupLHEF::setEvent(process)) return false;
    ++nRead_;
    return true;
  }
  long nRead() const { return nRead_; }
private:
  long limit_, nRead_ = 0;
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
  "  --jet-r R          anti-kT radius (default 0.4)\n"
  "  --jet-ptmin X      jet pT threshold in GeV (default 10)\n"
  "  --jet-ymax Y       jet |rapidity| cut, <= 0 for none (default 5)\n"
  "  --max-errors N     abort after N failed events (default 10% of N+1)\n"
  "  --set 'K = V'      extra Pythia setting (repeatable); a change to a\n"
  "                     locked setting needs --allow-unsafe\n"
  "  --allow-unsafe     allow --set to override locked settings\n"
  "  --allow-shower-mismatch  run on events generated for another shower\n"
  "  --print N          list the first N showered events (default 0)\n";
}

int main(int argc, char* argv[]) {
  std::string lhePath, out, mode = "auto", pdf = "13", decayMec = "auto";
  std::string stableList = "6,23,24,25";
  long nRequested = -1, maxErrors = -1;
  long seed = 20261215;
  bool eventSeeds = false;
  int nBornCli = -999, nPrint = 0;
  bool allowUnsafe = false, allowMismatch = false;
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
    else if (a == "--jet-r") acfg.jetR = std::atof(next().c_str());
    else if (a == "--jet-ptmin") acfg.jetPtMin = std::atof(next().c_str());
    else if (a == "--jet-ymax") acfg.jetYMax = std::atof(next().c_str());
    else if (a == "--max-errors") maxErrors = std::atol(next().c_str());
    else if (a == "--set") extra.push_back(next());
    else if (a == "--allow-unsafe") allowUnsafe = true;
    else if (a == "--allow-shower-mismatch") allowMismatch = true;
    else if (a == "--print") nPrint = std::atoi(next().c_str());
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::cerr << "Unknown argument " << a << "\n"; usage(argv[0]);
      return 1; }
  }
  if (lhePath.empty() || out.empty()) { usage(argv[0]); return 1; }
  if (seed < 1 || seed > 900000000) {
    std::cerr << "Error: --seed must be in 1..900000000\n"; return 1; }
  if (mode != "auto" && mode != "nominal" && mode != "delta"
      && mode != "deltar") { std::cerr << "Error: bad --mode\n"; return 1; }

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

  // ---- event loop --------------------------------------------------------
  std::ofstream csv((out + ".csv").c_str());
  if (!csv) { std::cerr << "Error: cannot write " << out << ".csv\n"; return 1; }
  csv << CSV_HEADER << "\n";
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
          << "nan,nan,nan,nan\n";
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
        << fmt(o->hM) << "," << fmt(o->sumPtCheck) << "\n";
  };

  // Status codes: 0 ok; 1 Pythia failed on this event; 2 skipped by Pythia
  // inside a later next() call; 4 ok but Pythia weight sign differs from
  // the LHE weight; 8 ok but non-finite observable or momentum imbalance.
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
  long nRead = std::max(done, reader->nRead());
  csv.close();
  pythia.stat();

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
  sum.close();

  for (const auto& n : notes) std::cerr << n << "\n";
  std::cout << "DELTAR_SHOWER_SUMMARY mode=" << runMode << " read=" << nRead
            << " ok=" << nOk << " failed=" << nFailed << " skipped=" << nLost
            << " sigma=" << sigma << " +- " << sigmaErr << " pb"
            << " csv=" << out << ".csv" << std::endl;
  return status;
}
