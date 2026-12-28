// Predict the next label using only a histogram of observed symbols.
// Each hidden triple can have zero through three revealed positions.
// Penalize partial triples by a factor t. With t=1 recover a uniformly
// shuffled balanced bag. Each forecast conditions on a sample of size
// h+1, with the last of these h+1 observations withheld.
#pragma once
#include "balanced.hpp"

namespace cohort {
using inventory::Counts;
using inventory::Weights;
using inventory::M;
constexpr int G=100;
constexpr int Models=5;
constexpr double factors[Models]={1.,.72,.42,.22,.08};
constexpr double prior[Models]={.5,.125,.125,.125,.125};

struct Table {
  // The coefficients of (1+3tz+3tz^2+z^3)^g are at most 8^100.
  double f[G+1][3*G+2]{};
  explicit Table(double t){
    f[0][0]=1;
    for(int g=0;g<G;++g)for(int i=0;i<=3*g;++i){
      double v=f[g][i];
      f[g+1][i]+=v;
      f[g+1][i+1]+=3*t*v;
      f[g+1][i+2]+=3*t*v;
      f[g+1][i+3]+=v;
    }
  }
};

inline const Table& table(int mode){
  static const Table tabs[]={Table(factors[0]),Table(factors[1]),Table(factors[2]),
                             Table(factors[3]),Table(factors[4])};
  return tabs[mode];
}

struct Estimate {
  double mass=0;
  Weights joint{};
  bool fit(const Counts& x,int k,int lo,int hi,int mode){
    *this=Estimate{};
    if(k<2||k>M||lo<1||hi>G||hi<lo||mode<0||mode>=Models)
      throw std::invalid_argument("invalid cluster model");
    int h=0,peak=0;
    for(int i=0;i<k;++i){
      if(x[i]<0)throw std::invalid_argument("negative count");
      if(x[i]>3*hi)return false;
      h+=x[i];peak=std::max(peak,x[i]);
    }
    lo=std::max(lo,(h+3)/3);
    if(lo>hi)return false;
    auto& a=table(mode).f;
    for(int b=lo/k;b<=hi/k;++b){
      if(peak>3*b+3)continue;
      // For G=kb+r, the coefficient of y^r sums over all possible
      // assignments of the r extra triples.
      double left[M+1][M+1]{};
      left[0][0]=1;
      for(int i=0;i<k;++i){
        double u=a[b][x[i]],v=a[b+1][x[i]];
        for(int r=0;r<=i;++r){
          left[i+1][r]+=left[i][r]*u;
          left[i+1][r+1]+=left[i][r]*v;
        }
      }
      double adj[M+1]{};
      double binomial=1.;
      for(int r=0;r<k;++r){
        int g=b*k+r;
        if(g>=lo&&g<=hi)adj[r]=1./(binomial*a[g][h+1]);
        binomial*=double(k-r)/double(r+1);
      }
      // Since the product is multilinear, an exact replacement of the
      // ith factor is a dot product with its two partial derivatives.
      // Reverse the coefficient recursion once to obtain all k forecasts.
      for(int i=k-1;i>=0;--i){
        int c=x[i];
        double du=0,dv=0;
        for(int r=0;r<=i;++r){
          du+=left[i][r]*adj[r];dv+=left[i][r]*adj[r+1];
          adj[r]=a[b][c]*adj[r]+a[b+1][c]*adj[r+1];
        }
        joint[i]+=(c+1.)*(du*a[b][c+1]+dv*a[b+1][c+1]);
      }
    }
    const double scale=1./((hi-lo+1.)*(h+1.));
    for(int i=0;i<k;++i){joint[i]*=scale;mass+=joint[i];}
    return mass>0;
  }
};

struct Prediction {
  Weights base{},clustered{},mixture{};
  double odds=0;
  bool fit(const Counts& x,int k=15,int lo=73,int hi=95){
    *this=Prediction{};
    double sum=0,regular=0;
    for(int j=0;j<Models;++j){
      Estimate e;
      if(!e.fit(x,k,lo,hi,j))return false;
      for(int i=0;i<k;++i){
        if(!j)base[i]=e.joint[i]/e.mass;
        else clustered[i]+=prior[j]*e.joint[i];
        mixture[i]+=prior[j]*e.joint[i];
      }
      sum+=prior[j]*e.mass;
      if(!j)regular=prior[j]*e.mass;
    }
    double tilted=0;
    for(int i=0;i<k;++i)tilted+=clustered[i];
    if(!(sum>0&&regular>0&&tilted>0))return false;
    for(int i=0;i<k;++i){mixture[i]/=sum;clustered[i]/=tilted;}
    odds=tilted/regular;
    return true;
  }
};
}  // namespace cohort
