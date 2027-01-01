// FFV1L2_1_UPDATE<RA,4>: the generated updater against one that shares its products
#include "LoopHelAmps_loop_sm.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
using namespace madmatrix;
namespace cur {
#include "cur.inc"
}
static inline cxtype_sv mi(const cxtype_sv& z){ return cxtype_sv(-z.imag(), z.real()); } // i z
template<int RA,int LCUT> __attribute__((noinline)) void fact(const cxtype_sv* __restrict__ A,const cxtype_sv* __restrict__ B,const fptype_sv* __restrict__ P,const fptype M,cxtype_sv* __restrict__ W)
{
  constexpr int NA=loop::ncoef(RA),NW=loop::ncoef(RA+1); constexpr const loop::Product<RA,1>& pos=loop::product<RA,1>;
  for(int n=0;n<LCUT*NW*4;n++) W[n]=cxzero_sv();
  const cxtype_sv e0=B[4],e1=B[5],f0=B[24],f1=B[25],g0=B[46],g1=B[47],h0=B[66],h1=B[67];
  const fptype_sv pp=P[0]+P[3],pm=P[0]-P[3]; const cxtype_sv pt(P[1],P[2]),pc(P[1],-P[2]);
  for(int i=0;i<LCUT;i++) for(int l=0;l<NA;l++){
    const cxtype_sv* a=A+(i*NA+l)*4; cxtype_sv* w=W+i*NW*4;
    const cxtype_sv u0=a[0]*e0+a[1]*f0,u1=a[0]*e1+a[1]*f1,v0=a[2]*g0+a[3]*h0,v1=a[2]*g1+a[3]*h1;
    cxtype_sv* q=w+pos.pos[l][0]*4;
    q[0]+=pp*u0+pt*u1+M*v0; q[1]+=pm*u1+pc*u0+M*v1; q[2]+=pm*v0-pt*v1+M*u0; q[3]+=pp*v1-pc*v0+M*u1;
    q=w+pos.pos[l][1]*4; q[0]+=u0;q[1]+=u1;q[2]+=v0;q[3]+=v1;
    q=w+pos.pos[l][2]*4; q[0]+=u1;q[1]+=u0;q[2]-=v1;q[3]-=v0;
    const cxtype_sv iu0=mi(u0),iu1=mi(u1),iv0=mi(v0),iv1=mi(v1);
    q=w+pos.pos[l][3]*4; q[0]+=iu1;q[1]-=iu0;q[2]-=iv1;q[3]+=iv0;
    q=w+pos.pos[l][4]*4; q[0]+=u0;q[1]-=u1;q[2]-=v0;q[3]+=v1;
  }
}
static double rnd(){ return 2.*drand48()-1.; }
static void fill(cxtype_sv* p,int n){ double* d=reinterpret_cast<double*>(p); for(size_t i=0;i<n*sizeof(cxtype_sv)/8;i++) d[i]=rnd(); }
template<int RA> void run(){
  constexpr int NA=loop::ncoef(RA),NW=loop::ncoef(RA+1);
  alignas(64) static cxtype_sv A[4*NA*4],B[80],W1[4*NW*4],W2[4*NW*4],V[6]; static fptype_sv P2[4],P1[4];
  fill(A,16*NA); fill(V,6); cxtype_sv C; fill(&C,1); for(int m=0;m<4;m++) for(size_t k=0;k<sizeof(fptype_sv)/8;k++) reinterpret_cast<double*>(P2+m)[k]=300*rnd();
  static fptype_sv pv[4]; for(auto& x:pv) x=fptype_sv{}+111.; ALOHAOBJ v; v.pvec=pv; v.w=reinterpret_cast<decltype(v.w)>(V);
  const double M=173.;
  cur::FFV1L2_1<KernelAccessWavefunctions<false>>(P2,v,C,M,1.5,P1,B);
  cur::FFV1L2_1_UPDATE<RA,4>(A,B,W1); fact<RA,4>(A,B,P1,M,W2);
  double big=0,dif=0; for(size_t i=0;i<16*NW*sizeof(cxtype_sv)/8;i++){ double x=reinterpret_cast<double*>(W1)[i],y=reinterpret_cast<double*>(W2)[i]; big=std::max(big,std::fabs(x)); dif=std::max(dif,std::fabs(x-y)); }
  const int n=40000/NA; std::vector<double> t1,t2;
  for(int r=0;r<41;r++){ auto a=std::chrono::steady_clock::now(); for(int k=0;k<n;k++){ cur::FFV1L2_1_UPDATE<RA,4>(A,B,W1); asm volatile("":::"memory"); }
    auto b=std::chrono::steady_clock::now(); for(int k=0;k<n;k++){ fact<RA,4>(A,B,P1,M,W2); asm volatile("":::"memory"); } auto c=std::chrono::steady_clock::now();
    t1.push_back(std::chrono::duration<double,std::nano>(b-a).count()/n); t2.push_back(std::chrono::duration<double,std::nano>(c-b).count()/n); }
  std::sort(t1.begin(),t1.end()); std::sort(t2.begin(),t2.end()); const int L=sizeof(fptype_sv)/8;
  printf("rank %d lanes %d: generated %.1f ns/event  factorised %.1f ns/event  x%.2f   relative difference %.1e\n",RA,L,t1[20]/L,t2[20]/L,t1[20]/t2[20],dif/big);
}
int main(){ run<0>(); run<1>(); run<2>(); run<3>(); }
