// First-emission test for stable top pairs. This hook is never installed by
// the ordinary validation driver. The hard, auxiliary and production shower
// random number streams do not supply any of its skip decisions.
#ifndef MG7_TEST_TOP_ANGULAR_VETO_H
#define MG7_TEST_TOP_ANGULAR_VETO_H
#include "Pythia8/Pythia.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace MG7AngularTest {

using Pythia8::Event;
using Pythia8::Vec4;
constexpr double pi = 3.14159265358979323846;
constexpr double CF = 4./3.;

// The per-flow weights below are specific to the two QCD Born amplitudes
// gg, qqbar -> ttbar. This is the scalar strict-soft expression in angular.f.
// Input is in the pre-branching Born CM. Legs 0 and 1 are massless directions,
// legs 2 and 3 are the top and antitop. For qqbar, leg 0 is the quark.
struct Angle {
  double ratio = 1., x = 0., prob = 0., scale = 0.;
};

inline Angle angle(std::array<Vec4,4> b, Vec4 k, bool gg, double c,
                   double fixedAlpha = 0.) {
  Angle result;
  result.scale = (b[2]+b[3]).mCalc();
  if (!(result.scale > 0. && k.pAbs() > 0.))
    throw std::runtime_error("Invalid top or gluon momentum");
  const Vec4 n = k / k.pAbs();
  const double C = gg ? 3. : CF;
  std::array<double,4> u, mass2, end;
  for (int i = 0; i < 4; ++i) {
    b[i] /= (i < 2) ? b[i].pAbs() : b[i].e();
    u[i] = 1. - dot3(b[i], n);
    if (u[i] <= 0.) return result;
    mass2[i] = i < 2 ? 0. : std::max(0., 1.-b[i].pAbs2());
    end[i] = (i < 2 && gg) ? 1.5 : CF;
  }
  double den = 2.*C*(1./u[0]+1./u[1]);
  for (int i : {2,3}) {
    double z = 1. - mass2[i]/(2.*u[i]);
    den += CF*b[i].pAbs()*(1.+z*z)/u[i];
  }
  const auto antenna = [&](int i, int j) {
    double w = 2.*(1.-dot3(b[i],b[j]))/(u[i]+u[j]);
    return end[i]*(w-mass2[i]/u[i])/u[i] + end[j]*(w-mass2[j]/u[j])/u[j];
  };
  double elcf = antenna(0,2)+antenna(1,3);
  if (gg) {
    double t1 = 1.-dot3(b[0],b[2]), t2 = 1.-dot3(b[1],b[2]);
    double a = t2/t1, d = t1/t2;
    elcf = antenna(0,1) + (a*elcf + d*(antenna(0,3)+antenna(1,2)))/(a+d);
  }
  result.ratio = elcf/den;
  // Beam pT is invariant under the Born longitudinal boost.
  result.x = k.pT()/result.scale;
  if (!std::isfinite(result.ratio) || !std::isfinite(result.x))
    throw std::runtime_error("Nonfinite angular response");
  if (c == 0. || result.x <= 0. || result.x >= 1.) return result;
  double alpha = fixedAlpha > 0. ? fixedAlpha
    : .118/(1.+.118*23./(6.*pi)*std::log(result.scale/91.1876));
  double l = std::log(result.x), x2 = result.x*result.x;
  result.prob = (1.-std::clamp(result.ratio,0.,1.))*x2/(x2+c*c)
    * (-std::expm1(-2.*alpha*C/pi*l*l));
  if (!(result.prob >= 0. && result.prob < 1.))
    throw std::runtime_error("Invalid veto probability");
  return result;
}

// Match the profile of the MC terms in this particular MG7 benchmark.
// gfunction(1-xi,1,-.1,2) multiplies only types 12 and 13.
inline double softWeight(double xi) {
  if (xi <= .01) return 0.;
  if (xi >= .10) return 1.;
  double t = 10.*xi;
  return t*t/(t*t+(1.-t)*(1.-t));
}

// Proxy for alpha_s(MG) / alpha_s(PT_evol). Use a fixed five-flavour,
// one-loop denominator. No extrapolation of the coefficient above one.
inline double runningWeight(double aqcd, double pt) {
  if (!(std::isfinite(pt) && pt > 0. && aqcd > 0. && aqcd < 1.))
    throw std::runtime_error("Invalid scales in running factor");
  double inverse = 1./.118 + 23./(6.*pi)*std::log(pt/91.1876);
  return std::clamp(aqcd * inverse, 0., 1.);
}

class Hook : public Pythia8::UserHooks {
public:
  enum Policy { userVeto, keepGlobal, restartOnce };

  Hook(const std::string& prefix, double c, bool split, double alpha,
       Policy policy, double rate, bool shape)
    : cut(c), forceFirst(split), fixedAlpha(alpha), rule(policy), mix(rate), shaped(shape),
      ledger(prefix+".veto.csv") {
    if (shaped && (rule != restartOnce || fixedAlpha != 0.))
      throw std::runtime_error("Soft profile needs single retry and running coupling");
    if (!(mix >= 0. && mix <= 1.) || (mix != 1. && rule != restartOnce))
      throw std::runtime_error("Invalid restart fraction");
    if (!ledger || !(cut >= 0. && cut <= 1.) || !(alpha >= 0. && alpha <= .118))
      throw std::runtime_error("Invalid angular hook setup");
    ledger << "ievt,isorh,channel,first,gluon,scale,x,rho,p,tries,veto_isr,"
              "veto_fsr,accepted,steps,subsequent,sum_p,var_p,force,rule,mix,"
              "u1,discard,local_fsr,global_fsr,repeat,parton_tries,first_pt"
           << (shaped ? ",xi,pt_evol,aqcd,soft_factor,running_factor" : "") << '\n'
           << std::setprecision(17);
  }

  void reset(long index, int type, long seed, double alphaQCD) {
    if (type != 1 && type != 2) throw std::runtime_error("Missing S/H tag");
    event = index;
    sh = type;
    aqcd = alphaQCD;
    xi = evol = 0.;
    soft = running = 1.;
    state = (uint64_t(seed) << 32) ^ uint64_t(index);
    // Scramble each event key before using it as a separate stream.
    nextWord();
    state = nextWord();
    tries = visr = vfsr = starts = steps = later = 0;
    firstKind = channel = gluon = 0;
    sumP = varP = 0.;
    firstAngle = {};
    globalFSR = localFSR = nRetry = 0;
    u1 = pT1 = -1.;
    lastPT = std::numeric_limits<double>::infinity();
    retryPending = false;
    counter = infoPtr->getCounter(40);
  }

  void finish() {
    // This private diagnostic is specific to 8.318. Native delayed
    // accept/reject trials are disabled, so a nonzero increment here
    // must come entirely from this hook.
    if (infoPtr->getCounter(40) != counter+(rule == keepGlobal ? visr+vfsr : 0))
      throw std::runtime_error("Unexpected internal shower rejection");
    if (rule == keepGlobal) infoPtr->setCounter(40,counter);
    if (infoPtr->getCounter(14) != 1+nRetry || infoPtr->getCounter(15) != 1 ||
        starts > 1 || nRetry > 1 || retryPending)
      throw std::runtime_error("Unexpected retry or extra acceptance on " +
          std::to_string(event) + ", tries " + std::to_string(infoPtr->getCounter(14))
          + ", steps " + std::to_string(steps) + ", restarts " + std::to_string(nRetry));
    const bool discard = firstAngle.prob > 0. && (forceFirst || u1 < firstAngle.prob);
    if (discard != (visr+vfsr > 0) || (rule == restartOnce && discard != (nRetry == 1)))
      throw std::runtime_error("First angular decision mismatch");
    if ((sh == 2 && (tries || visr || vfsr)) ||
        (sh == 1 && (starts != steps || tries != visr + vfsr + starts)))
      throw std::runtime_error("Unexpected accepted first-branch count");
    ledger << event << ',' << sh << ',' << channel << ',' << firstKind
           << ',' << gluon << ',' << firstAngle.scale << ',' << firstAngle.x
           << ',' << firstAngle.ratio << ',' << firstAngle.prob << ',' << tries
           << ',' << visr << ',' << vfsr << ',' << starts << ',' << steps
           << ',' << later << ',' << sumP << ',' << varP << ',' << forceFirst
           << ',' << rule << ',' << mix << ',' << u1 << ',' << discard
           << ',' << localFSR << ',' << globalFSR << ',' << nRetry
           << ',' << infoPtr->getCounter(14) << ',' << pT1;
    if (shaped)
      ledger << ',' << xi << ',' << evol << ',' << aqcd << ',' << soft << ',' << running;
    ledger << '\n';
    if (!ledger) throw std::runtime_error("Cannot write angular diagnostic");
  }

  bool canVetoISREmission() override { return true; }
  bool canVetoFSREmission() override { return true; }
  bool doVetoISREmission(int old, const Event& e, int sys) override {
    return candidate(old,e,sys,true);
  }
  bool doVetoFSREmission(int old, const Event& e, int sys, bool decay) override {
    return !decay && candidate(old,e,sys,false);
  }
  // Count the first successful branch independently of the candidate callback.
  bool canVetoStep() override { return true; }
  bool retryPartonLevel() override { return rule == restartOnce; }
  bool doVetoStep(int, int nISR, int nFSR, const Event&) override {
    if (retryPending) {
      if (nISR+nFSR != 1 || nRetry != 0)
        throw std::runtime_error("Expected first shower branch");
      retryPending = false;
      ++nRetry;
      lastPT = std::numeric_limits<double>::infinity();
      return true; // Retry the same LHE once, unconditionally keep this new shower.
    }
    if (sh == 1 && nISR+nFSR == 1) ++steps;
    return false;
  }

private:
  const double cut;
  const bool forceFirst;
  const double fixedAlpha;
  const Policy rule;
  const double mix;
  const bool shaped;
  double xi = 0., evol = 0., aqcd = 0., soft = 1., running = 1.;
  bool retryPending = false;
  int counter = 0, localFSR = 0, globalFSR = 0, nRetry = 0;
  double u1 = -1., pT1 = -1., lastPT = 0.;
  std::ofstream ledger;
  int sh = 0, tries = 0, visr = 0, vfsr = 0, starts = 0, steps = 0, later = 0;
  int firstKind = 0, channel = 0, gluon = 0;
  long event = -1;
  double sumP = 0., varP = 0.;
  uint64_t state = 0;
  Angle firstAngle;

  // SplitMix64, the high 53 bits of one fresh word per candidate.
  uint64_t nextWord() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  bool candidate(int old, const Event& e, int sys, bool isr) {
    if (sh != 1 || sys != 0) return false;
    // At either callback the subsystem still points at the parent momenta.
    // A successful emission (including a quark) increases sizeOut. A veto
    // does not, so the next lower trial still gets its own decision.
    const auto& systems = *partonSystemsPtr;
    if (systems.sizeOut(0) > 2) { ++later; return false; }
    if (systems.sizeOut(0) != 2) throw std::runtime_error("Unexpected S Born");
    int a = systems.getInA(0), b = systems.getInB(0);
    int t = systems.getOut(0,0), tb = systems.getOut(0,1);
    if (e[t].id() == -6) std::swap(t,tb);
    bool gg = e[a].id() == 21 && e[b].id() == 21;
    if (!gg && e[a].id() < 0) std::swap(a,b);
    if (e[t].id() != 6 || e[tb].id() != -6 ||
        (!gg && (e[a].id() < 1 || e[a].id() > 5 || e[a].id() != -e[b].id())))
      throw std::runtime_error("Expected a QCD top-pair Born");
    int emitted = -1;
    for (int j = old; j < e.size(); ++j)
      if (e[j].status() == (isr ? 43 : 51) && (isr || e[j].id() == 21)) {
        if (emitted >= 0) throw std::runtime_error("Duplicate emission");
        emitted = j;
      }
    if (emitted < 0) throw std::runtime_error("Missing emitted parton");
    bool isG = e[emitted].id() == 21;
    const double pt = infoPtr->pTnow();
    if (pt > lastPT*(1.+1.e-10))
      throw std::runtime_error("Unordered emission after veto");
    lastPT = pt;
    bool local = false;
    if (!isr) {
      bool global = false;
      for (int j = old; j < e.size(); ++j) {
        if (e[j].statusAbs() == 53) local = true;
        if (e[j].status() == 52) global = true;
      }
      if (local == global) throw std::runtime_error("Unknown FSR recoil");
    }
    Angle f;
    if (isG) {
      std::array<Vec4,4> p = {e[a].p(),e[b].p(),e[t].p(),e[tb].p()};
      Vec4 k = e[emitted].p(), pair = p[2]+p[3];
      if (pair.pT() > 1.e-7*pair.e())
        throw std::runtime_error("Unexpected transverse Born recoil");
      for (auto& v : p) v.bstback(pair);
      k.bstback(pair);
      f = angle(p,k,gg,cut,fixedAlpha);
      if (shaped && !tries) {
        // xi uses the real CM, while the angular model uses the Born CM.
        Vec4 real = pair;
        if (isr) {
          int rad = -1, rec = -1;
          for (int j = old; j < e.size(); ++j) {
            if (e[j].status() == -41) rad = j;
            if (e[j].status() == -42) rec = j;
          }
          if (rad < 0 || rec < 0) throw std::runtime_error("Missing incoming ISR pair");
          real = e[rad].p()+e[rec].p();
        }
        Vec4 emission = e[emitted].p();
        emission.bstback(real);
        xi = 2.*emission.e()/real.mCalc();
        if (!(xi > 0. && xi <= 1.+1.e-10))
          throw std::runtime_error("Invalid emitted energy fraction");
        evol = e[emitted].scale();
        soft = softWeight(xi);
        running = runningWeight(aqcd,evol);
        f.prob *= soft*running;
      }
    } else if (!isr || e[emitted].idAbs() < 1 || e[emitted].idAbs() > 5)
      throw std::runtime_error("Unexpected first emission");
    f.prob *= nRetry ? 0. : mix;
    if (++tries == 1) {
      channel = gg ? 21 : e[a].id();
      firstKind = isr ? 1 : 2;
      gluon = isG;
      firstAngle = f;
    }
    double u = double(nextWord() >> 11)*0x1.0p-53;
    if (tries == 1) { u1 = u; pT1 = pt; }
    bool force = forceFirst && tries == 1 && f.prob > 0.;
    if (!force) {
      sumP += f.prob;
      varP += f.prob*(1.-f.prob);
    }
    if (force || u < f.prob) {
      if (isr) ++visr;
      else ++vfsr;
      if (rule == restartOnce) {
        retryPending = true;
        return false; // Wait for doVetoStep to request a fresh parton level.
      }
      // The unmodified 8.318 user veto restores momenta but still counts
      // a timelike proposal in globalRecoilMode=2. This comparison only
      // mimics the compensation used by an internal veto. Limit the
      // counter change to this event and test the actual recoil below.
      if (rule == keepGlobal) infoPtr->addCounter(40);
      return true;
    }
    if (!isr) {
      if (local) ++localFSR;
      else ++globalFSR;
    }
    ++starts;
    return false;
  }
};

} // namespace MG7AngularTest
#endif
