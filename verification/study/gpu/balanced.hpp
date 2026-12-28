// Finite-population posterior for a random permutation of a balanced bag
// of triples. A hypothesis specifies k colours and g groups. The g mod k
// extra groups are assigned to a uniformly random subset of the colours.
// A uniform prior over a RANGE of group counts avoids using the true size.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace inventory {
constexpr int M=20,Limit=320;
using Counts=std::array<int,M>;
using Weights=std::array<double,M>;
struct LogFacts {
  double value[Limit+1]{};
  LogFacts(){for(int i=1;i<=Limit;++i)value[i]=value[i-1]+std::log(double(i));}
};
struct Posterior {
  Weights next{};
  double mean=0,evidence=0;
  int possible=0;

  // Relative evidence is measured against i.i.d. equal probabilities for
  // the same observed ordered prefix. Prior group counts run from lo..hi.
  bool calculate(const Counts& seen,int k,int lo,int hi){
    *this=Posterior{};
    if(k<2||k>M||lo<1||hi<lo||hi>Limit/3)throw std::logic_error("invalid inventory");
    int n=0,peak=0;
    for(int i=0;i<k;++i){
      if(seen[i]<0)throw std::logic_error("negative inventory");
      n+=seen[i];peak=std::max(peak,seen[i]);
    }
    if(n>=3*hi)return false;
    static const LogFacts log;
    const double* fact=log.value;
    double common=n*std::log(double(k))-std::log(double(hi-lo+1));
    for(int bundles=lo/k;bundles<=hi/k;++bundles){
      const int b=3*bundles;
      if(peak>b+3)continue;
      Weights odds{};
      double base=common;
      // Factor the larger falling factorial out of both alternatives.
      // (b)_a / (b+3)_a cancels to the ratio of two cubic products.
      for(int i=0;i<k;++i){
        int r=b-seen[i];
        if(r>=0)odds[i]=double((r+1)*(r+2)*(r+3))/((b+1)*(b+2)*(b+3));
        base+=fact[b+3]-fact[r+3];
      }
      // Coefficients of the prefix and suffix products of (odds_i + x).
      // No subtraction or polynomial division, including forced extras.
      double left[M+1][M+1]{},right[M+1][M+1]{};
      left[0][0]=right[k][0]=1;
      for(int i=0;i<k;++i)for(int j=0;j<=i;++j){
        left[i+1][j]+=odds[i]*left[i][j];left[i+1][j+1]+=left[i][j];
        right[k-i-1][j]+=odds[k-i-1]*right[k-i][j];right[k-i-1][j+1]+=right[k-i][j];
      }
      for(int r=std::max(0,lo-bundles*k);r<=std::min(k-1,hi-bundles*k);++r){
        int total=3*(bundles*k+r),remaining=total-n;
        double z=left[k][r];
        if(z<=0||!remaining||total<n)continue;
        double logMass=base-fact[k]+fact[r]+fact[k-r]-fact[total]+fact[remaining];
        double weight=std::exp(logMass)*z;
        ++possible;evidence+=weight;mean+=weight*total;
        for(int i=0;i<k;++i){
          double above=0;
          for(int j=std::max(0,r-k+i);j<=std::min(i,r-1);++j)
            above+=left[i][j]*right[i+1][r-1-j];
          // P(extra_i | seen,g) = above / z.
          // More than b observed forces this colour into the large bag.
          // Keep a depleted colour exactly at zero, even with fast math.
          double balance=seen[i]>b?double(b+3-seen[i]):b-seen[i]+3.*(above/z);
          next[i]+=weight*(balance/remaining);
        }
      }
    }
    if(!(evidence>0))return false;
    mean/=evidence;
    double sum=0;
    for(int i=0;i<k;++i){next[i]/=evidence;sum+=next[i];}
    if(std::abs(sum-1.)>1.e-7)throw std::logic_error("inconsistent inventory posterior");
    return true;
  }
};

struct Pair {
  Posterior first;
  Weights following[M]{};
  bool fit(Counts seen,int k,int lo,int hi){
    int observed=0;
    for(int i=0;i<k;++i)observed+=seen[i];
    // Require at least two further cards under each feasible hypothesis.
    lo=std::max(lo,(observed+4)/3);
    if(lo>hi||!first.calculate(seen,k,lo,hi))return false;
    for(int i=0;i<k;++i){
      if(first.next[i]<=0){following[i]=first.next;continue;}
      ++seen[i];
      Posterior after;
      if(!after.calculate(seen,k,lo,hi))throw std::logic_error("unreachable positive branch");
      following[i]=after.next;
      --seen[i];
    }
    return true;
  }
};
} // namespace inventory
