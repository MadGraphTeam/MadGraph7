#include "Pythia8Plugins/DeltaRShower.h"
#include "Pythia8Plugins/DeltaREvolution.h"
#include <cmath>
#include <stdexcept>
#include <iostream>
extern "C" int mg7_deltar_init_inputs_v1(const double*, const double*, double*);
extern "C" int mg7_deltar_alpha_v1(int,double,double*);
extern "C" int mg7_deltar_pdf_v1(int,int,double,double,double*);
void check(bool pass) {
  if (!pass) throw std::runtime_error("profile check failed");
}
int main() {
  double a = 0., v[5], beam[] = {6500., 6500.}, mass[] = {1.5,4.8};
  check(mg7_deltar_alpha_v1(1,2.,&a) && mg7_deltar_pdf_v1(1,21,.1,2.,&a));
  check(mg7_deltar_init_inputs_v1(beam,mass,v) == 0);
  Pythia8::DeltaRShower shower(6500.,6500.,0);
  Pythia8::DeltaREvolution api(shower.pythiaObject());
  const auto& p=api.profile;
  check(v[0] == p.isrPT0 && v[1]==p.isrPTmin && v[2]==p.fsrPTmin &&
        v[3]==p.forcedCharm && v[4]==p.forcedBottom);
  for (double q : {1.,1.5, 2., 4.8, 5., 13., 800.}) {
    for (int side : {1,2}) for (int f : {1, 21, -4, -2, 5}) {
      check(!mg7_deltar_pdf_v1(side,f,.04,q,&a));
      check(a == api.xf(side,f,.04,q)/.04);
    }
    check(!mg7_deltar_alpha_v1(0,q,&a) && a==p.fsrAlphaS(q));
    check(!mg7_deltar_alpha_v1(1,q,&a) && a==p.isrAlphaS(q));
  }
  check(mg7_deltar_alpha_v1(0,0.,&a));
  check(mg7_deltar_pdf_v1(1,21,2.,3.,&a));
  mass[1]=5.5;
  check(!mg7_deltar_init_inputs_v1(beam,mass,v) && std::abs(v[4]-5.5*std::sqrt(2.))<1e-12);
  std::cout << "Interface checks passed.\n";
}
