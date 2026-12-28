// Freeze a different public forecast for each eligible click. The dynamic
// program integrates over results, including "nothing playable appeared".
#pragma once
#include "cascade.hpp"
#include "rescue.hpp"
#include "balanced.hpp"
namespace lane {
struct Rates {
  std::shared_ptr<anticipate::SymbolNet> reader;
  int center=0,mode=0,minimum=0;
  double delayed=0,feedback=0;
  template<class Get,class Path>void load(Get get,Path file){
    auto src=file("STUDY_SCOUT");
    if(!src)return;
    reader=std::make_shared<anticipate::SymbolNet>();
    center=get("STUDY_SCOUT_CENTER",0);
    mode=get("STUDY_SCOUT_MODE",0);
    minimum=get("STUDY_SCOUT_MIN",25);
    delayed=get("STUDY_SCOUT_DIM",0)*.01;
    feedback=get("STUDY_SCOUT_UPDATE",0)*.01;
    if(!reader->load(src)||center<0||center>10||mode<0||mode>6||minimum<0||minimum>1000||
       delayed<0||delayed>1||feedback<0||feedback>2)throw std::runtime_error("invalid spatial forecast");
  }
  using Chance=std::array<double,K>;
  static Cascade::Conditional scale(Chance w,int n,int mass,int chance){
    Cascade::Conditional out{};
    double total=0;
    for(int t=0;t<n;++t)total+=w[t];
    if(!(total>0.)||chance<0||chance>mass)throw std::logic_error("invalid reveal distribution");
    int missing=chance;
    for(int t=0;t<n;++t){
      double expected=chance*w[t]/total;
      out[t]=int(expected);missing-=out[t];w[t]=expected-out[t];
    }
    if(missing<0||missing>n)throw std::logic_error("rounding");
    while(missing--){
      auto pos=std::max_element(w.begin(),w.begin()+n);
      ++out[pos-w.begin()];*pos=-1;
    }
    out[n]=mass-chance;
    return out;
  }
  bool freeze(const View& raw,const Skyline& original,const std::vector<int>& priority,
              Cascade::Mask& heads,Cascade::Law& law)const{
    if(!reader)return true;
    using F=Frontier;
    auto candidates=heads;
    int added=0;
    for(int i:priority)if(added<center&&!(heads&F::bit(i))&&raw.pile[i]>=0){
      candidates|=F::bit(i);++added;
    }
    if(!candidates)return false;
    const int n=original.q.types;
    if(n<1||n>K||n>=MAXT)return false;
    // Pool unseen symbols for the learned classifier. Map the prediction
    // back into the current player's labels, dividing that one category
    // evenly over the as-yet unnamed symbols.
    View v=raw;
    int label[K],known=0;
    std::fill_n(label,K,-1);
    for(int t:v.type)label[t]=1;
    for(int t:v.pastType)label[t]=1;
    for(int& t:label)if(t>=0)t=known++;
    if(!known||known>=MAXT)return false;
    inventory::Pair bag;
    if(mode>=3){
      inventory::Counts counts{};
      int lower=0;
      for(int t=0;t<n;++t){
        counts[t]=original.q.took[t]+original.q.free[t]+original.q.dim[t];
        lower+=counts[t];
      }
      for(int depth:raw.pile)lower+=std::max(0,depth);
      if(n<2||!bag.fit(counts,n,std::max(73,(lower+2)/3),95))return false;
    }
    for(int& t:v.type)t=label[t];
    for(int& t:v.pastType)t=label[t];
    for(int& t:v.bar){if(label[t]<0)return false;t=label[t];}
    Skyline g;
    if(!g.read(v,std::max(15,known)))return false;
    Context context(v,std::max(15,known)+1);
    anticipate::Belief belief;
    if(context.distinct!=known)return false;
    for(auto m=candidates;m;m&=m-1){
      int i=F::firstBit(m);
      auto init=frontier::predict(v,context,i,known);
      auto estimate=belief.before(v,context,g,i,init);
      anticipate::Symbols rows;
      rows.fill(v,context,g,i,estimate);
      auto y=reader->predict(rows);
      // Only side piles with a visible next layer have probability one.
      // Else approximate at most one result by a clipped expected count.
      double bright=std::max(0.,y.lit),dim=delayed*std::max(0.,y.count-y.lit);
      const bool pile=raw.pile[i]>0;
      double probability=pile?1.:std::min(1.,bright+dim);
      if(!pile&&probability*1000<minimum)continue;
      heads|=F::bit(i);
      auto& slot=law.data[i];
      slot=std::make_unique<Cascade::Law::Head>();
      int mass=int(std::round(probability*law.mass));
      Chance joint{};
      for(int t=0;t<n;++t){
        int u=label[t]<0?known:label[t];
        double divisor=label[t]<0?(n-known):1;
        if(mode==1)joint[t]=1.;
        else if(mode==2)joint[t]=init[u]/divisor;
        else joint[t]=((pile?1.:bright)*y.bright[u]+(pile?0.:dim)*y.fresh[u])/divisor;
        joint[t]=std::max(1.e-15,joint[t]);
      }
      auto& cond=slot->value;
      if(mode>=3){
        double z=std::accumulate(joint.begin(),joint.end(),0.);
        auto combine=[&](const inventory::Weights& posterior){
          Chance updated{};
          double amount=0;
          for(int t=0;t<n;++t){
            double base=joint[t]/z,now=posterior[t],old=bag.first.next[t];
            updated[t]=mode==3?now:mode==4?.5*(base+now):mode==5?
                base*(now+.001)/(old+.001):std::sqrt(base*now);
            amount+=updated[t];
          }
          return scale(amount>0.?updated:joint,n,law.mass,mass);
        };
        cond[0]=combine(bag.first.next);
        cond[n+1]=cond[0];
        for(int x=0;x<n;++x)cond[x+1]=combine(bag.following[x]);
        continue;
      }
      cond[0]=scale(joint,n,law.mass,mass);
      cond[n+1]=cond[0];
      for(int first=0;first<n;++first){
        // Optional count update after X. The catalogue estimate deliberately
        // ignores any remaining inventory that is not publicly inferable.
        if(!feedback)cond[first+1]=cond[0];
        else{
          int seen=original.q.took[first]+original.q.free[first]+original.q.dim[first];
          Chance w=joint;
          w[first]*=std::max(.05,1.-feedback/std::max(1,16-seen));
          cond[first+1]=scale(w,n,law.mass,mass);
        }
      }
    }
    return heads!=0;
  }
};
} // namespace lane
