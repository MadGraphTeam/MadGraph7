// ===== born_response additions (private copy of the validation driver) =====
// Leading-order shower response B*K_PY of ordinary MC@NLO-Delta on a TRUE
// Born sample. Injected by build.py into a private copy of the fixed-coupling
// driver (local_radiation/build/fixed.cc). Nothing here is used by any
// production run. Derived from local_radiation/ref_limit/rl_inject.cc.
//
// Start scales (BR_SCALE, applied in doVetoProcessLevel before showering):
//   keep    LHE scales unchanged.
//   native  the MC@NLO-Delta S-event law of scale_module.f90
//           (compute_shower_scale_nbody, PYTHIA8 scalar S scales):
//             smin = max(0.1 ref, 3), smax = max(ref, smin + 3) (<= sqrt s),
//             Q = smin + r (smax - smin), r = sqrt(u)/(sqrt(u)+sqrt(1-u)),
//           u uniform from a private generator seeded by (BR_USEED, event).
//           ISR start scales and the process scale are Q; every FSR dipole
//           scalup_i_j of the file gets min(Q, cap_ij) with the Pythia
//           dipole bound of mcatnlo_delta_scales.f90 (pythia8_starting_scales):
//             cap_ij = 0.5 sqrt((m_ij - m_j)^2 - m_i^2), m_ij = |p_i + p_j|.
//   max     the same with u = 1 (Q = smax). The analysis then weights each
//           first-emission record at evolution scale t by
//           P(Q(u) > t) = 1 - x^2/(x^2+(1-x)^2), x = (t - smin)/(smax - smin),
//           i.e. the u-average done analytically (conditional expectation).
//   lheu    Q = SCALUP of the file, caps recomputed (identity test of the
//           cap formula and of the rewriting against 'keep').
//   fixed   Q = BR_QFIX (GeV), for scans.
// BR_NOCAP=1: FSR dipoles start at Q too (control of the dipole bound).
// ref (BR_REF): scalup (SCALUP of a Born-only file, which MG7 writes as
//   max(global_ref_scale, 3)), ht2 (sum of final-state m_T / 2) or mhat
//   (invariant mass of the final state).
// BR_RECORD=<prefix>: veto every ISR/FSR branching of the hard system with
//   t >= BR_TLOW (1 GeV) and record it: a Poisson process with Pythia's
//   first-emission intensity on the unchanged Born state (see rl_inject.cc,
//   including the counter-40 compensation for globalRecoilMode = 2;
//   BR_NOBALANCE=1 disables it). Forced heavy-quark ISR conversions below
//   2 m^2 are accepted and flagged.
// BR_FROZEN=1, BR_PSET=<n>: ISR PDF ratios at mu_F^2 = (H_T/2)^2 of the Born
//   times BR_FROZEN_MULT^2 (FrozenPDF wrapper), else running (pT^2) with the
//   wrapper's set.

#include <random>

struct BRState { bool frozen = false; double q2 = -1.; double mult2 = 1.; };
static BRState brState;

class BRFrozenPDF : public PDF {
public:
  explicit BRFrozenPDF(PDFPtr in) : PDF(2212), inner(in) {}
  void invalidate() { xSav = -1.; Q2Sav = -1.; idSav = 9; }
private:
  PDFPtr inner;
  void xfUpdate(int, double x, double Q2) override {
    double q2 = (brState.frozen && brState.q2 > 0.) ? brState.q2 * brState.mult2 : Q2;
    xg = inner->xf(21, x, q2);
    xd = inner->xf(1, x, q2);    xu = inner->xf(2, x, q2);
    xs = inner->xf(3, x, q2);    xc = inner->xf(4, x, q2);
    xb = inner->xf(5, x, q2);
    xdbar = inner->xf(-1, x, q2); xubar = inner->xf(-2, x, q2);
    xsbar = inner->xf(-3, x, q2); xcbar = inner->xf(-4, x, q2);
    xbbar = inner->xf(-5, x, q2); xgamma = inner->xf(22, x, q2);
    idSav = 9;
  }
};
static std::shared_ptr<BRFrozenPDF> brPdfA, brPdfB;

static double brEnv(const char* k, double d) {
  const char* v = std::getenv(k); return v ? std::atof(v) : d;
}
static std::string brEnvS(const char* k, const std::string& d) {
  const char* v = std::getenv(k); return v ? std::string(v) : d;
}

class BRHooks : public UserHooks {
public:
  BRHooks(const CountingLHEF* rd, const LheFile& lhe)
    : rd_(rd), lhe_(lhe) {
    scaleMode_ = brEnvS("BR_SCALE", "keep");
    refMode_ = brEnvS("BR_REF", "scalup");
    useed_ = (uint64_t) brEnv("BR_USEED", 1.);
    qfix_ = brEnv("BR_QFIX", -1.);
    tlow_ = brEnv("BR_TLOW", 1.);
    ptKeep_ = brEnv("BR_PTKEEP", 8.);
    record_ = std::getenv("BR_RECORD") != nullptr;
    debugN_ = (long) brEnv("BR_DEBUG", 0.);
    nocap_ = std::getenv("BR_NOCAP") != nullptr;
    balance_ = !std::getenv("BR_NOBALANCE");
    sqrtS_ = lhe.eA + lhe.eB;
    eBeam_ = std::max(1., 0.5 * sqrtS_);
    std::string prefix = brEnvS("BR_RECORD", brEnvS("BR_EVT", ""));
    if (record_) {
      rec_.open((prefix + ".rec.csv").c_str());
      rec_ << "ievt,kind,t,ptpair,in1,in2,a,b,ptemit,global,forced\n";
    }
    if (!prefix.empty()) {
      evt_.open((prefix + ".evt.csv").c_str());
      evt_ << "ievt,id1,id2,muf,x1,x2,mpair,ypair,ref,smin,smax,u,q,scalup,"
              "ncap,capmin,nrec,ntries,maxdev\n";
    }
  }
  ~BRHooks() override { flush(); }
  long nMismatch() const { return nMismatch_; }
  double maxDev() const { return maxDevAll_; }

  bool canVetoProcessLevel() override { return true; }
  bool doVetoProcessLevel(Event& process) override {
    flush();
    cur_ = rd_->nRead() - 1;
    // Born kinematics.
    double ht = 0.;
    Vec4 pair, fin;
    for (int i = 1; i < process.size(); ++i) {
      if (!process[i].isFinal()) continue;
      ht += process[i].mT();
      fin += process[i].p();
      int a = process[i].idAbs();
      if (a == 6 || a == 11 || a == 13 || a == 25) pair += process[i].p();
    }
    muf_ = std::max(2., 0.5 * ht);
    brState.q2 = muf_ * muf_;
    if (brPdfA) brPdfA->invalidate();
    if (brPdfB) brPdfB->invalidate();
    id1_ = process[3].id(); id2_ = process[4].id();
    x1_ = (process[3].e() + std::abs(process[3].pz())) / (2. * eBeam_);
    x2_ = (process[4].e() + std::abs(process[4].pz())) / (2. * eBeam_);
    mpair_ = pair.mCalc(); ypair_ = pair.rap();
    const LheEvent* e = (cur_ >= 0 && cur_ < long(lhe_.events.size()))
      ? &lhe_.events[cur_] : nullptr;
    scalup_ = e ? e->scalup : process.scale();
    // Reference scale.
    if (refMode_ == "ht2") ref_ = 0.5 * ht;
    else if (refMode_ == "mhat") ref_ = fin.mCalc();
    else ref_ = scalup_;
    smin_ = std::max(0.1 * ref_, 3.);
    smax_ = std::max(ref_, smin_ + 3.);
    smax_ = std::min(smax_, sqrtS_);
    smin_ = std::min(smin_, smax_);
    smin_ = std::max(smin_, 3.);
    smax_ = std::max(smax_, smin_ + 3.);
    u_ = -1.; q_ = -1.; ncap_ = 0; capmin_ = -1.; maxdev_ = 0.;
    if (scaleMode_ != "keep") {
      if (scaleMode_ == "native") {
        std::mt19937_64 g(useed_ * 1000003ULL + 7919ULL * (uint64_t) cur_ + 17ULL);
        u_ = std::uniform_real_distribution<double>(0., 1.)(g);
        double r = std::sqrt(u_) / (std::sqrt(u_) + std::sqrt(1. - u_));
        q_ = smin_ + r * (smax_ - smin_);
      } else if (scaleMode_ == "max") { u_ = 1.; q_ = smax_; }
      else if (scaleMode_ == "lheu") q_ = scalup_;
      else if (scaleMode_ == "fixed") q_ = qfix_;
      else { std::cerr << "bad BR_SCALE " << scaleMode_ << "\n"; std::exit(2); }
      // Dipole scales of the file: ISR (LHE index 1,2) = Q, FSR capped by
      // the dipole bound with MG's on-shell masses (light partons massless).
      std::map<int, double> minNew, minOld;
      auto mOnShell = [](const Particle& p) {
        return (p.idAbs() <= 5 || p.id() == 21) ? 0. : p.m(); };
      if (infoPtr->scales)
        for (auto& kv : infoPtr->scales->attributes) {
          if (kv.first.compare(0, 7, "scalup_") != 0) continue;
          int li = 0, lj = 0;
          if (std::sscanf(kv.first.c_str() + 7, "%d_%d", &li, &lj) != 2) continue;
          if (kv.second <= 0.) continue;  // switched-off radiator: keep
          double old = kv.second, val = q_;
          if (li > 2) {
            const Particle& pi = process[li + 2];
            const Particle& pj = process[lj + 2];
            double mi = mOnShell(pi), mj = mOnShell(pj);
            Vec4 tot = pi.p() + pj.p();
            double mdip = std::sqrt(std::max(0., tot.m2Calc()));
            double b2 = (mdip - mj - mi) * (mdip - mj + mi);
            double cap = 0.5 * std::sqrt(std::max(0., b2));
            val = nocap_ ? q_ : std::min(q_, cap);
            ++ncap_;
            if (capmin_ < 0. || cap < capmin_) capmin_ = cap;
          }
          if (scaleMode_ == "lheu") {
            double dev = std::abs(val - old) / std::max(1., old);
            maxdev_ = std::max(maxdev_, dev);
          }
          if (cur_ < debugN_)
            std::cerr << "BR_DEBUG " << cur_ << " " << kv.first << " old " << old
                      << " new " << val << " Q " << q_ << "\n";
          minNew[li] = minNew.count(li) ? std::min(minNew[li], val) : val;
          minOld[li] = minOld.count(li) ? std::min(minOld[li], old) : old;
          kv.second = val;
        }
      // Production scales as LHAupLHEF sets them from <scales>: the
      // minimum over the particle's scalup_i_* (SCALUP if none). These are
      // the ISR start scales and the FSR start of dipoles without a key.
      process.scale(q_);
      for (int i = 1; i < process.size(); ++i) {
        int m1 = process[i].mother1();
        bool in = (m1 == 1 || m1 == 2) && process[i].status() < 0;
        bool out = (m1 == 3 || m1 == 4) && i > 4;
        if (!(in || out) || process[i].colType() == 0) continue;
        int li = i - 2;
        double expOld = minOld.count(li) ? std::min(scalup_, minOld[li]) : scalup_;
        double dev = std::abs(process[i].scale() - expOld) / std::max(1., expOld);
        if (dev > 1e-6) { ++nMismatch_; maxdev_ = std::max(maxdev_, dev); }
        process[i].scale(minNew.count(li) ? std::min(q_, minNew[li]) : q_);
      }
      maxDevAll_ = std::max(maxDevAll_, maxdev_);
    } else {
      q_ = process.scale();
    }
    lastTry_ = -1; ntries_ = 0; nrec_ = 0; pend_.str(""); pend_.clear();
    has_ = true;
    return false;
  }

  bool canVetoISREmission() override { return record_; }
  bool doVetoISREmission(int sizeOld, const Event& event, int iSys) override {
    sync();
    if (iSys != 0) return false;
    double t = infoPtr->pTnow();
    int iMot = 0, iSis = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() == -41) iMot = i;
      else if (event[i].status() == 43) iSis = i;
    }
    int side = (iMot > 0 && event[iMot].pz() < 0.) ? 1 : 0;
    int in1 = id1_, in2 = id2_;
    if (iMot > 0) { if (side == 0) in1 = event[iMot].id(); else in2 = event[iMot].id(); }
    if (iMot > 0 && event[iMot].id() == 21) {
      int iDau = event[iMot].daughter2();
      int idD = (iDau > 0) ? event[iDau].idAbs() : 0;
      if (idD == 4 || idD == 5) {
        double m = (idD == 4) ? std::max(1.2, particleDataPtr->m0(4))
                              : std::max(4.0, particleDataPtr->m0(5));
        if (t * t <= 2. * m * m * (1. + 1e-9)) {  // forced: accept, flag
          record(event, 1, t, in1, in2, 21, iSis > 0 ? event[iSis].id() : 0,
                 iSis > 0 ? event[iSis].pT() : -1., -1, 1);
          return false;
        }
      }
    }
    if (t < tlow_) return false;
    record(event, 1, t, in1, in2, iMot > 0 ? event[iMot].id() : 0,
           iSis > 0 ? event[iSis].id() : 0, iSis > 0 ? event[iSis].pT() : -1., -1, 0);
    if (balance_) infoPtr->addCounter(40);
    return true;
  }

  bool canVetoFSREmission() override { return record_; }
  bool doVetoFSREmission(int sizeOld, const Event& event, int iSys,
    bool inResonance) override {
    sync();
    if (inResonance || iSys != 0) return false;
    double t = infoPtr->pTnow();
    if (t < tlow_) return false;
    int ia = 0, ib = 0, n52 = 0;
    for (int i = sizeOld; i < event.size(); ++i) {
      if (event[i].status() == 51) { if (ia == 0) ia = i; else ib = i; }
      if (event[i].status() == 52) ++n52;
    }
    double ptEmit = -1.;
    if (ia > 0 && ib > 0)
      ptEmit = (event[ia].idAbs() == 6) ? event[ib].pT()
             : (event[ib].idAbs() == 6) ? event[ia].pT()
             : std::min(event[ia].pT(), event[ib].pT());
    record(event, 2, t, id1_, id2_, ia > 0 ? event[ia].id() : 0,
           ib > 0 ? event[ib].id() : 0, ptEmit, n52 >= 2 ? 1 : 0, 0);
    if (balance_) infoPtr->addCounter(40);
    return true;
  }

private:
  void sync() {
    long now = infoPtr->getCounter(14);
    if (now == lastTry_) return;
    lastTry_ = now; ++ntries_;
    pend_.str(""); pend_.clear(); nrec_ = 0;
  }
  void record(const Event& event, int kind, double t, int in1, int in2,
              int a, int b, double ptEmit, int global, int forced) {
    Vec4 p;
    for (int i = 1; i < event.size(); ++i)
      if (event[i].isFinal() && (event[i].idAbs() == 6 || event[i].idAbs() == 11
          || event[i].idAbs() == 13 || event[i].idAbs() == 23 || event[i].idAbs() == 25)) p += event[i].p();
    double pt = p.pT();
    ++nrec_;
    if (!forced && std::max(pt, ptEmit) < ptKeep_) return;
    pend_ << cur_ << "," << kind << "," << t << "," << pt << "," << in1 << ","
          << in2 << "," << a << "," << b << "," << ptEmit << "," << global
          << "," << forced << "\n";
  }
  void flush() {
    if (!has_) return;
    if (record_) rec_ << pend_.str();
    if (evt_.is_open())
      evt_ << cur_ << "," << id1_ << "," << id2_ << "," << muf_ << "," << x1_
           << "," << x2_ << "," << mpair_ << "," << ypair_ << "," << ref_ << ","
           << smin_ << "," << smax_ << "," << u_ << "," << q_ << "," << scalup_
           << "," << ncap_ << "," << capmin_ << "," << nrec_ << "," << ntries_
           << "," << maxdev_ << "\n";
    has_ = false;
  }
  const CountingLHEF* rd_;
  const LheFile& lhe_;
  std::string scaleMode_, refMode_;
  uint64_t useed_ = 1;
  double qfix_ = -1., tlow_ = 1., ptKeep_ = 8., sqrtS_ = 0., eBeam_ = 1.;
  bool record_ = false, balance_ = true, nocap_ = false;
  std::ofstream rec_, evt_;
  std::ostringstream pend_;
  bool has_ = false;
  long cur_ = -1, lastTry_ = -1, nMismatch_ = 0, debugN_ = 0;
  int id1_ = 0, id2_ = 0, ntries_ = 0, ncap_ = 0;
  long nrec_ = 0;
  double muf_ = 0., x1_ = 0., x2_ = 0., mpair_ = 0., ypair_ = 0.;
  double ref_ = 0., smin_ = 0., smax_ = 0., u_ = -1., q_ = -1., scalup_ = 0.;
  double capmin_ = -1., maxdev_ = 0., maxDevAll_ = 0.;
};
// ===== end born_response additions =====
