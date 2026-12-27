// Two successive clears under uncertain pile tops. Non-revealing
// trajectories are reduced to unions of prerequisites, while every
// information-producing tap is separated from the decisions it informs.
#pragma once
#include "frontier.hpp"
#include <array>
#include <stdexcept>
namespace lane {
struct DoubleDraw {
  using G=Frontier;
  using Mask=G::Set;
  using Score=std::int64_t;
  static constexpr int Max=G::Capacity;
  struct State {
    Mask used=0,heads=0;
    unsigned char count[K]{};
    int tray=0,groups=0;
  };
  State initial;
  // The extra bits are local to one reveal history. Never reuse a mask
  // (or a cache indexed by that mask) after changing a fresh face.
  Mask closures[Max]{},colors[K]{};
  int kind[Max]{},left[Max]{},rate[K]{};
  int n,k,look,repeat,extra,total=0;
  int nodes=0,budget;
  bool stopped=false,fold;
  Score power[5]{1};

  DoubleDraw(const G& g,int types,const int* piles,const int* weights,int depth,
             int repeatMass,int bonus,int work,bool compress=true)
     :n(g.size),k(types),look(depth),repeat(repeatMass),extra(bonus),budget(work),fold(compress){
    if(n<=0||depth<0||depth>4||k<1||k>K||n+depth>Max||repeat<0||repeat>512||
       work<1||bonus<0||bonus>400||G::count(g.enabled)!=n)throw std::invalid_argument("two clear settings");
    for(int t=0;t<k;++t){
      if(weights[t]<0||weights[t]>512||g.bar[t]<0||g.bar[t]>2)throw std::invalid_argument("two clear inventory");
      total+=rate[t]=weights[t];colors[t]=g.color[t];
      initial.count[t]=g.bar[t];initial.tray+=g.bar[t];
    }
    if(!total||total+repeat>512||initial.tray!=g.occupied||initial.tray>=7)
      throw std::invalid_argument("two clear mass");
    total+=repeat;
    for(int j=1;j<=look;++j)power[j]=power[j-1]*total;
    for(int i=0;i<n;++i){
      kind[i]=g.suit[i];closures[i]=g.closure[i];left[i]=piles[i];
      if(kind[i]<0||kind[i]>=k||left[i]<0||(left[i]&&closures[i]!=G::bit(i)))
        throw std::invalid_argument("two clear stack");
      if(left[i])initial.heads|=G::bit(i);
    }
  }
  Score denominator()const{return power[look];}
  Score maximum(int d)const{return (100+extra)*power[d];}
  bool charge(){
    if(++nodes<=budget)return true;
    stopped=true;return false;
  }
  bool click(State& s,int i)const{
    if(s.used&G::bit(i)||(closures[i]&~(s.used|G::bit(i))))return false;
    int t=kind[i];
    if(s.tray==6&&s.count[t]!=2)return false;
    s.used|=G::bit(i);
    ++s.tray;
    if(++s.count[t]==3){
      s.count[t]=0;s.tray-=3;++s.groups;
    }
    return true;
  }

  // Enumerate closures which score exactly the first next clear and
  // require no revealed card. A blocked head may be neither the target
  // nor a prerequisite. If another type could finish earlier, that
  // smaller closure is itself enumerated; its continuation can replay
  // the deferred actions. Accept=true lets the caller stop early.
  template<class Accept>bool clears(const State& s,Mask blocked,const Accept& accept){
    const int room=7-s.tray;
    for(int t=0;t<k;++t){
      const int need=3-s.count[t];
      Mask available=colors[t]&~(s.used|blocked);
      if(need>room||G::count(available)<need)continue;
      const auto test=[&](Mask v){
        if(!charge())return true;
        if((v&blocked)||G::count(v)>room||G::count(v&colors[t])!=need)return false;
        for(Mask other=v&~colors[t];other;){
          const int u=kind[G::firstBit(other)];
          if(s.count[u]+G::count(v&colors[u])>=3)return false;
          other&=~colors[u];
        }
        return accept(v);
      };
      for(Mask x=available;x;x&=x-1){
        Mask a=closures[G::firstBit(x)]&~s.used;
        if(need==1){if(test(a))return true;continue;}
        if((a&blocked)||G::count(a)>room)continue;
        for(Mask y=x&(x-1);y;y&=y-1){
          Mask b=a|(closures[G::firstBit(y)]&~s.used);
          if(need==2){if(test(b))return true;continue;}
          if((b&blocked)||G::count(b)>room)continue;
          for(Mask z=y&(y-1);z;z&=z-1)
            if(test(b|(closures[G::firstBit(z)]&~s.used)))return true;
        }
      }
    }
    return false;
  }
  Score best(const State& s,int d){
    if(!charge())return 0;
    const Score cap=maximum(d);
    if(s.groups>=2)return cap;
    if(s.groups==1&&!extra)return cap;
    const Mask probes=d?s.heads&~s.used:0;
    Score value=100*s.groups*power[d];
    if(s.groups==1){
      // Any known first triple finishes the second objective, even if
      // there are intervening observations. They may simply be ignored.
      if(clears(s,0,[](Mask){return true;}))return stopped?0:cap;
    }else{
      clears(s,probes,[&](Mask m){
        State p=s;
        p.used|=m;p.groups=1;p.tray+=G::count(m)-3;
        for(Mask a=m;a;a&=a-1){
          int t=kind[G::firstBit(a)];
          if(++p.count[t]==3)p.count[t]=0;
        }
        value=std::max(value,best(p,d));
        return stopped||value==cap;
      });
    }
    // A first reveal not preceded by a clear may always move left past
    // all non-revealing actions. Pile tops are legal now, and until the
    // first hit a permutation cannot cause an earlier overflow.
    for(Mask a=probes;a&&value<cap&&!stopped;a&=a-1){
      int i=G::firstBit(a);
      if(s.tray<6||s.count[kind[i]]==2)value=std::max(value,open(s,i,d));
    }
    return stopped?0:value;
  }
  Score open(State s,int i,int d){
    if(d<=0||left[i]<=0||!click(s,i))throw std::logic_error("illegal probe");
    if(s.groups==2||(s.groups&&!extra))return maximum(d);
    const int pos=n+look-d;
    const Mask bit=G::bit(pos);
    closures[pos]=bit;left[pos]=left[i]-1;
    if(left[pos])s.heads|=bit;
    int multiplicity[K]{};
    for(int t=0;t<k;++t){
      int dest=t;
      // Unused types with the same inventory and fixed base mass are
      // exchangeable. Any repeat bonus belongs to this draw, not to the
      // representative of the equivalence class.
      if(fold&&!(colors[t]&~s.used)){
        for(int u=0;u<t;++u)if(s.count[t]==s.count[u]&&rate[t]==rate[u]&&!(colors[u]&~s.used)){
          dest=u;break;
        }
      }
      multiplicity[dest]+=rate[t]+(t==kind[i]?repeat:0);
    }
    Score sum=0;
    for(int t=0;t<k&&!stopped;++t)if(multiplicity[t]){
      kind[pos]=t;colors[t]|=bit;
      sum+=multiplicity[t]*best(s,d-1);
      colors[t]^=bit;
    }
    return stopped?0:sum;
  }
  Score first(int i){
    if(stopped||i<0||i>=n||closures[i]!=G::bit(i))return -1;
    State s=initial;
    if(s.tray==6&&s.count[kind[i]]!=2)return -1;
    if(look&&left[i])return open(s,i,look);
    if(!click(s,i))return -1;
    return best(s,look);
  }
};

struct DoublePolicy {
  using G=Frontier;
  using Score=DoubleDraw::Score;
  int depth=0,bonus=0,flags=0,mode=0,margin=0,start=0,budget=0;
  template<class Get>void configure(Get get){
    depth=get("STUDY_FUTURE",0);
    if(!depth)return;
    bonus=get("STUDY_FUTURE_BONUS",100);
    flags=get("STUDY_FUTURE_FLAGS",0);
    mode=get("STUDY_FUTURE_MODE",0);
    margin=get("STUDY_FUTURE_MARGIN",0);
    start=get("STUDY_FUTURE_FROM",4);
    budget=get("STUDY_FUTURE_WORK",100000);
    if(depth<1||depth>4||bonus<0||bonus>400||flags<0||flags>15||mode<0||mode>4||
       margin<0||margin>10000||start<3||start>5||budget<1||budget>2000000)
      throw std::invalid_argument("future draw parameters");
  }
  int choice(const View& v,const Skyline& sky,const std::vector<int>& legal,
             const std::vector<float>& logits)const{
    const auto& q=sky.q;
    if(!depth||q.slot<start||q.slot>5||legal.size()<2||sky.n+depth>G::Capacity||
       (q.hit&&!(flags&8)))return -1;
    const int old=int(std::max_element(logits.begin(),logits.end())-logits.begin());
    if(v.pile[legal[old]]<=0&&!(flags&1))return -1;
    if((flags&4)&&!q.held[v.type[legal[old]]])return -1;
    int piles[G::Capacity]{},count=0;
    for(auto i:legal)if(v.pile[i]>0){
      piles[i]=std::min(depth,v.pile[i]);++count;
    }
    if(count==0||count>4||(count==1&&piles[legal[old]]&&!(flags&2)))return -1;
    G g;
    if(!g.prepare(v,sky,1,1)||G::count(g.enabled)!=g.size)return -1;
    if(!(flags&8)){
      const auto known=g.solve(0,g.occupied,1);
      if(g.exhausted||!known||known>=8)return -1;
    }
    int weights[K]{};
    for(int t=0;t<q.types;++t){
      int shown=q.took[t]+q.free[t]+q.dim[t];
      int need=(3-shown%3)%3;
      weights[t]=mode==1?std::max({1,need,16-shown}):
                 mode==2?1+2*need:mode==4?std::max({2,need,18-shown}):1;
    }
    DoubleDraw engine(g,q.types,piles,weights,depth,mode==3?1:mode==4?6:0,bonus,budget);
    Score ref=engine.first(legal[old]),best=ref;
    if(engine.stopped||ref<0||ref==engine.maximum(depth))return -1;
    int chosen=old;
    for(int j=0;j<int(legal.size());++j){
      if(j==old||(!(flags&2)&&!piles[legal[j]]))continue;
      Score value=engine.first(legal[j]);
      if(engine.stopped||value<0)return -1;
      if(value>best||(value==best&&logits[j]>logits[chosen])){
        chosen=j;best=value;
      }
      // If our model can already reach both goals for sure, further
      // ties are resolved by the host scores in the remaining loop.
    }
    if(best<=ref||(best-ref)*10000<=engine.maximum(depth)*margin)return -1;
    return chosen;
  }
  void apply(const View& v,const Skyline& sky,const std::vector<int>& legal,
             std::vector<float>& logits)const{
    int j=choice(v,sky,legal,logits);
    if(j>=0)logits[j]=*std::max_element(logits.begin(),logits.end())+.001f;
  }
};
} // namespace lane
