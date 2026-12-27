// Deterministic sequential halving at a single fully paired root. Each arm
// receives exactly the same initial stream of layouts and random deals.
// After the configured fraction of base visits, ordinary tree allocation
// resumes for hard positions. All visits still count against the same budget.
#pragma once
#include <bit>
namespace sheep::halving {
inline const int portion=variations::get("STUDY_HALVE",0);
inline const double regularization=.01*variations::get("STUDY_REG",12);
inline const double win=.01*variations::get("STUDY_SUCCESS",0);
struct Pool {
  int size=0,round=0,perStage=0;
  int keep[64];
  Pool(int n,int visits,bool eligible){
    if(!eligible||!portion||n<2||n>64)return;
    int stages=std::bit_width(unsigned(n-1));
    perStage=(visits*std::clamp(portion,0,100))/100/stages;
    if(perStage<n)return;
    size=n;
    for(int i=0;i<n;++i)keep[i]=i;
  }
  template<class T>
  int next(T& tree,const std::vector<Candidate>& choice,const std::vector<double>& wins){
    if(size<2)return -1;
    if(round==size*(perStage/size)){
      double score[64];
      for(int i=0;i<size;++i){
        const int id=keep[i];
        auto* at=tree.child(id);
        const int n=std::max(1,at->n.load(std::memory_order_relaxed));
        const double q=double(at->sum.load(std::memory_order_relaxed))/4294967296./n;
        const double odds=wins[id]/n;
        const double scale=.15+.85*std::min(1.,q*3.);
        score[id]=(1.-win)*q+win*odds+scale*regularization*
            std::log(std::max(.0001,double(choice[id].prior)))/std::sqrt(double(n));
      }
      std::stable_sort(keep,keep+size,[&](int a,int b){return score[a]>score[b];});
      size=(size+1)/2;
      round=0;
      if(size==1)return keep[0];
    }
    return keep[(round++)%size];
  }
};
} // namespace sheep::halving
