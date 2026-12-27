// Public short-horizon scheduling, distinguishing the old tray cards from
// new cards touched on a route. Each score refers to a SINGLE legal prefix.
#pragma once
#include "space.hpp"
#include <stdexcept>
namespace lane {
struct Clearance : Capacity {
  Bits paid[8]{},old[7]{},goal[K]{},struck[5]{};
  Bits one[K]{};
  int credit[K]{};
  // A bit for each card in the initial tray. For every one of its at
  // most 64 subsets, keep ALL possible first moves, not just a score.
  Bits feasible[64]{},pairs[K][K]{};
  int code[K]{};
  bool detail=false;
  int charge=0,room=0,horizon=0,depth=0,budget=0,nodes=0;
  bool stop=false;

  // At a deadline exactly as many tiles are needed as the budget permits:
  // only a first pick that belongs to that union can still work.
  static Bits restrictTo(Bits options,Bits scope,int limit){
    int slack=limit-count(scope);
    return slack>0?options:slack==0?(options&scope):0;
  }
  void walk(Bits previous,Bits used,unsigned hit,Bits matching,Bits allowed,int n,int base,int mask){
    if(n>=depth||stop)return;
    int bound=std::min(horizon,room+3*n);
    for(int k=0;k<num&&!stop;++k){
      const Pack& p=records[k];
      if(!p.accepts(hit)||(used&p.goal))continue;
      Bits scope=previous|p.need;
      Bits possible=restrictTo(allowed,scope,bound);
      if(!possible)continue;
      if(++nodes>budget){stop=true;return;}
      // Every pack has one colour. Charge starting tiles just once even if
      // this certificate contains a second group of that colour.
      unsigned symbol=p.initial|p.repeat;
      int label=first(symbol);
      int amount=base+((hit&symbol)?0:credit[label]);
      Bits same=matching|one[label];
      unsigned colors=hit|symbol;
      old[amount]|=possible;
      paid[amount]|=possible&~same;
      paid[amount+1]|=possible&same;
      goal[label]|=possible;
      struck[n+1]|=possible;
      int expanded=mask|code[label];
      if(detail){
        feasible[expanded]|=possible;
        if(!(hit&symbol))for(unsigned others=hit;others;others&=others-1){
          int t=first(others);
          pairs[std::min(label,t)][std::max(label,t)]|=possible;
        }
      }
      walk(scope,used|p.goal,colors,same,possible,n+1,amount,expanded);
    }
  }
  bool compute(const Frontier& g,int clicks,int effort,bool subsets=false){
    if(clicks<1||clicks>13-g.occupied||effort<1)return false;
    detail=subsets;
    if(g.occupied<0||g.occupied>6)return false;
    charge=g.occupied;room=7-charge;horizon=clicks;
    depth=(horizon+charge)/3;budget=effort;
    if(depth<1||depth>4)return false;
    for(int i=0;i<g.size;++i){
      closure[i]=g.closure[i];
      if(g.closure[i]==Frontier::bit(i)&&(charge<6||g.bar[g.suit[i]]==2)){
        legal|=bit(i);one[g.suit[i]]|=bit(i);
      }
    }
    if(!legal)return false;
    int cursor=0;
    for(int t=0;t<K;++t){
      credit[t]=g.bar[t];
      if(credit[t]<0||credit[t]>2||cursor+credit[t]>charge)return false;
      code[t]=((1<<credit[t])-1)<<cursor;
      cursor+=credit[t];
      color[t]=g.color[t];
      // Deliberately skip Capacity's abundant-bright shortcut. We need to
      // know which colours can be discharged together in a specific order.
      enumerate(t,credit[t],room);
      if(num>Limit)return false;
    }
    old[0]=paid[0]=struck[0]=legal;
    if(cursor!=charge)return false;
    feasible[0]=legal;
    walk(0,0,0,0,legal,0,0,0);
    // Downward closure. A path clearing S works for any demand D ⊆ S.
    if(detail&&!stop)
      for(int k=1;k<(1<<charge);k*=2)
        for(int d=0;d<(1<<charge);++d)if(d&k)feasible[d^k]|=feasible[d];
    return !stop;
  }
  Bits coverage(int i)const{
    Bits r=0;
    for(int d=0;d<(1<<charge);++d)if(feasible[d]&bit(i))r|=bit(d);
    return r;
  }
  unsigned variety(int i)const{
    unsigned kinds=0;
    for(int t=0;t<K;++t)if(goal[t]&bit(i))kinds|=1u<<t;
    return kinds;
  }
  int pairCount(int i)const{
    int result=0;
    for(int t=0;t<K;++t)if(goal[t]&bit(i))
      for(int u=t+1;u<K;++u)result+=bool(pairs[t][u]&bit(i));
    return result;
  }
  // sum_D odds^|D| over feasible D, expressed in equivalent free cards.
  // Zero for just the empty set, c if every request is possible.
  float menu(int i,int odds)const{
    Bits z=coverage(i);
    if(odds==1)return std::log2(float(count(z)));
    float sum=0.f;
    for(;z;z&=z-1){
      int n=std::popcount(unsigned(first(z)));
      sum+=odds==2?float(1<<n):1.f/float(1<<n);
    }
    return std::log(sum)/std::log(odds==2?3.f:1.5f);
  }
  int paidBy(int i)const{
    for(int j=charge+1;j>0;--j)if(paid[j]&bit(i))return j;
    return 0;
  }
  int oldBy(int i)const{
    for(int j=charge;j>0;--j)if(old[j]&bit(i))return j;
    return 0;
  }
  int hitsBy(int i)const{
    for(int j=depth;j>0;--j)if(struck[j]&bit(i))return j;
    return 0;
  }
  // Count different possible goals as alternatives, separately from
  // the simultaneous objectives above. Scores are ranking adjustments.
  float reward(int i,int rule)const{
    int oldTargets=0,options=0,exclusive=0,own=0,oldSingle=0;
    for(int t=0;t<K;++t)if(goal[t]&bit(i)){
      ++options;
      oldTargets+=credit[t];
      exclusive+=goal[t]==bit(i);
      oldSingle+=credit[t]>0;
      own+=bool(one[t]&bit(i));
    }
    int a=paidBy(i),b=oldBy(i),h=hitsBy(i);
    switch(rule){
      case 1:return float(a);
      case 2:return float(b);
      case 3:return float(oldTargets);
      case 4:return float(options);
      case 5:return float(own);
      case 6:return float(a+oldTargets)*.5f;
      case 7:return float(a==charge+1);
      case 8:return float(b==charge);
      case 9:return float(exclusive);
      case 10:return float(2*a+oldSingle+options)*.25f;
      case 11:return float(h);
      case 12:return float(h+a);
      case 13:return menu(i,1);
      case 14:return menu(i,0);
      case 15:return menu(i,2);
      case 16:return float(oldSingle);
      case 17:return std::log2(1.f+options+pairCount(i));
      case 18:return .5f*(menu(i,1)+std::log2(1.f+options+pairCount(i)));
      case 19:return .5f*(menu(i,1)+float(options));
      case 20:return .5f*(b+oldTargets);
      default:return 0.f;
    }
  }
};

struct ClearPolicy {
  int rule=0,allowance=0,minimum=0,effort=0,safeguard=0,ranks=0;
  float bonus=0.f;
  template<class Read>void configure(Read get){
    rule=get("STUDY_SETTLE",0);
    allowance=get("STUDY_WINDOW",11);
    minimum=get("STUDY_SETTLE_FROM",0);
    safeguard=get("STUDY_SETTLE_GUARD",0);
    ranks=get("STUDY_SETTLE_RANK",0);
    effort=get("STUDY_SETTLE_NODES",768);
    bonus=.01f*get("STUDY_SETTLE_BONUS",0);
    if(rule<0||rule>20||safeguard<0||safeguard>63||ranks<0||ranks>64||
       allowance<7||allowance>13||minimum<0||minimum>6||
       bonus<0||bonus>60||effort<1)throw std::runtime_error("invalid tray objective");
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,std::vector<float>& score)const{
    if(!rule||!bonus||g.q.slot<minimum||g.n>Frontier::Capacity)return;
    Frontier f;
    if(!f.prepare(v,g,3,0))return;
    Clearance info{};
    if(!info.compute(f,allowance-g.q.slot,effort,rule>=13||(safeguard&4)))return;
    Clearance::Bits expected=0;
    for(auto i:legal)expected|=Clearance::bit(i);
    if(expected!=info.legal)return;
    if(safeguard||ranks){
      int top=int(std::max_element(score.begin(),score.end())-score.begin()),i=legal[top];
      float reference=info.reward(i,rule);
      auto target=info.variety(i);
      auto required=(safeguard&4)?info.coverage(i):0;
      auto before=score;
      for(int j=0;j<int(legal.size());++j)if(j!=top){
        int a=legal[j];
        if(ranks){
          int rank=1;
          for(int u=0;u<int(legal.size());++u)
            rank+=before[u]>before[j]||(u<j&&before[u]==before[j]);
          if(rank>ranks)continue;
        }
        unsigned choice=info.variety(a);
        if((safeguard&1)&&std::popcount(choice)<=std::popcount(target))continue;
        if((safeguard&2)&&(target&~choice))continue;
        if((safeguard&4)&&(required&~info.coverage(a)))continue;
        if((safeguard&8)&&info.oldBy(a)<info.oldBy(i))continue;
        if((safeguard&16)&&info.reward(a,3)<=info.reward(i,3))continue;
        if((safeguard&32)&&info.hitsBy(a)<info.hitsBy(i))continue;
        float margin=info.reward(a,rule)-reference;
        if(margin>0.f)score[j]+=bonus*margin;
      }
      return;
    }
    float first=info.reward(legal.front(),rule);
    for(int j=1;j<int(legal.size());++j)
      score[j]+=bonus*(info.reward(legal[j],rule)-first);
  }
};
} // namespace lane
