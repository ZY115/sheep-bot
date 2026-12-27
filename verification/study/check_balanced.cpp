// No polynomial DP. Enumerate all subsets and run sampling without
// replacement literally, accounting for every possible total size.
#include "gpu/balanced.hpp"
#include <bit>
#include <iostream>
#include <random>
using namespace inventory;
int main(int argc,char** argv){
  int tests=argc>1?std::stoi(argv[1]):10000;
  std::mt19937 rng(284345791);
  int64_t feasible=0,branches=0,cases=0;
  double gap=0;
  auto check=[&](double x,double y){
    gap=std::max(gap,std::abs(x-y));
    if(!(std::abs(x-y)<5.e-9*(1.+std::abs(y))))throw std::logic_error("posterior mismatch");
  };
  for(int it=0;it<tests;++it){
    int k=2+rng()%8;
    int lo=1+rng()%15,hi=lo+rng()%7;
    Counts seen{};
    int n=rng()%(3*hi+1);
    for(int j=0;j<n;++j)++seen[rng()%k];
    Pair solution;
    bool ok=solution.fit(seen,k,lo,hi);
    lo=std::max(lo,(n+4)/3);
    double normal=0,mean=0;
    Weights p{},joint[M]{};
    for(int g=lo;g<=hi;++g){
      int subsets=0;
      for(int m=0;m<(1<<k);++m)subsets+=std::popcount(unsigned(m))==g%k;
      for(int m=0;m<(1<<k);++m)if(std::popcount(unsigned(m))==g%k){
        Counts supply{};
        int total=3*g;
        double weight=1./subsets/(hi-lo+1);
        for(int i=0;i<k;++i){
          supply[i]=3*(g/k+((m>>i)&1));
          for(int j=0;j<seen[i];++j){
            weight*=double(k*std::max(0,supply[i]))/total;
            --supply[i];--total;
          }
        }
        if(!weight)continue;
        ++cases;
        normal+=weight;mean+=weight*3*g;
        for(int i=0;i<k;++i){
          double a=weight*supply[i]/total;p[i]+=a;
          for(int j=0;j<k;++j)joint[i][j]+=a*(supply[j]-(i==j))/(total-1);
        }
      }
    }
    if(ok!=(normal>0))throw std::logic_error("support");
    if(!ok)continue;
    ++feasible;
    check(solution.first.evidence,normal);
    check(solution.first.mean,mean/normal);
    for(int i=0;i<k;++i){
      check(solution.first.next[i],p[i]/normal);
      for(int j=0;j<k;++j){
        check(solution.first.next[i]*solution.following[i][j],joint[i][j]/normal);
        ++branches;
      }
    }
  }
  std::cout<<tests<<" bags "<<feasible<<" supported "<<cases<<" viable components "
           <<branches<<" joint probabilities max absolute error "<<gap<<"\n";
}
