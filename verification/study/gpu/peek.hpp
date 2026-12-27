// First-pile information set. The first such pick exposes one extra card
// whose face is unknown until then. Further reveals are deliberately omitted.
// Conditional on the recognized DAG only; no access to the underlying deal.
#pragma once
#include "frontier.hpp"
#include <memory>
#include <numeric>
#include <stdexcept>

namespace lane {
struct Peek {
  using F=Frontier;
  using Set=F::Set;
  static constexpr int None=K;
  struct Value {
    // before(): one bound per possible symbol if known in advance, the
    // value ignoring the bonus, and the best shared-prefix weighted score.
    // after(): separate scores can be used because the new face is public.
    int shared=0;
    unsigned char face[K+1]{};
    void join(const Value& v,int kinds){
      shared=std::max(shared,v.shared);
      face[None]=std::max(face[None],v.face[None]);
      for(int t=0;t<kinds;++t)face[t]=std::max(face[t],v.face[t]);
    }
    int total(const int* weights,int kinds)const{
      int cost=0;
      for(int t=0;t<kinds;++t)cost+=weights[t]*face[t];
      return cost;
    }
  };
  struct Position {
    int held[K]{},slot=0,groups=0,paid=0;
    Position(const Peek& engine,Set m,int token,int second=None){
      auto& f=engine.g;
      for(int t=0;t<engine.kinds;++t){
        int n=f.bar[t]+F::count(f.color[t]&m)+(t==token)+(t==second);
        held[t]=n%3;
        slot+=held[t];
        groups+=n/3;
        if(n>=3)paid+=f.bar[t];
      }
      if(slot>6||groups>engine.depth)throw std::logic_error("invalid conditional search state");
    }
  };
  const F& g;
  Set piles=0;
  int kinds=0,depth=0,credit=0,limit=0,nodes=0;
  int weights[K]{},mass=0;
  bool stop=false;
  // Collisions can evict an entry, never stand for an equal state.
  static constexpr int Entries=1024;
  struct Stored {Set m;Value score;};
  struct Terminal {Set m;int symbol,value;};
  Stored fork[Entries]{};
  Terminal closed[Entries]{};
  static int index(Set m){return int((std::uint64_t(m)*0x9e3779b97f4a7c15ull)>>54);}
  Peek(const F& f,Set hidden,int types,int horizon,int paid,int budget,const int* prior=nullptr):
       g(f),piles(hidden),kinds(types),depth(horizon),credit(paid),limit(budget){
    if(f.size<1||f.size>F::Capacity||kinds<1||kinds>K||depth<1||depth>4||
       credit<0||credit>16||limit<1)throw std::logic_error("peek configuration");
    for(int t=0;t<kinds;++t){
      weights[t]=prior?prior[t]:1;
      if(weights[t]<0||weights[t]>4096)throw std::logic_error("reveal weight");
      mass+=weights[t];
    }
    if(!mass)throw std::logic_error("empty prior");
    for(Set p=piles;p;p&=p-1){
      int i=F::firstBit(p);
      if(i>=g.size||g.closure[i]!=F::bit(i))throw std::logic_error("pile top not initially free");
    }
  }
  int utility(const Position& s)const{return 8*s.groups+credit*s.paid;}
  bool room(){if(!stop&&++nodes>limit)stop=true;return !stop;}

  // Remove every action not needed for the first clear from its prefix.
  // Before the peek that closure must not consume a pile top. With a known
  // bonus, pay for a missing copy only when it closes its own group.
  template<class Emit>void variants(Set used,const Position& s,Set forbidden,int tokens,Emit emit){
    const int space=7-s.slot;
    for(int t=0;t<kinds&&!stop;++t){
      int want=3-s.held[t];
      if(want>space)continue;
      Set available=g.color[t]&~used;
      int count=F::count(available);
      if(count+tokens<want)continue;
      auto offer=[&](Set m,int n){
        if(stop||((m&forbidden)!=0))return;
        int extra=want-n;
        if(extra<0||extra>tokens||F::count(m)+extra>space||F::count(m&available)!=n)return;
        for(Set rest=m&~available;rest;){
          int u=g.suit[F::firstBit(rest)];
          if(s.held[u]+F::count(m&g.color[u])>=3)return;
          rest&=~g.color[u];
        }
        emit(used|m,t,extra);
      };
      if(tokens>=want)offer(0,0);
      for(Set a=available;a&&!stop;a&=a-1){
        Set x=g.closure[F::firstBit(a)]&~used;
        if(F::count(x)>space||(x&forbidden))continue;
        offer(x,1);
        if(want==1)continue;
        for(Set b=a&(a-1);b&&!stop;b&=b-1){
          Set y=x|(g.closure[F::firstBit(b)]&~used);
          if(F::count(y)>space||(y&forbidden))continue;
          offer(y,2);
          if(want==2)continue;
          for(Set c=b&(b-1);c&&!stop;c&=c-1)
            offer(y|(g.closure[F::firstBit(c)]&~used),3);
        }
      }
    }
  }

  template<class Emit>void next(Set used,const Position& s,Set blocked,bool token,Emit emit){
    variants(used,s,blocked,int(token),[&](Set m,int t,int n){emit(m,n?t:None);});
  }

  // The exposed bonus has already been consumed. Only ordinary cards remain.
  int spent(Set used,int symbol){
    auto& memo=closed[index(used)^(symbol*73&(Entries-1))];
    if(used==memo.m&&memo.symbol==symbol)return memo.value;
    if(!room())return 0;
    Position s(*this,used,symbol);
    int value=utility(s);
    if(s.groups<depth)next(used,s,0,false,[&](Set m,int){
      value=std::max(value,spent(m,symbol));
    });
    if(!stop)memo={used,symbol,value};
    return value;
  }
  Value search(Set used){
    // Taking any pile head marks the information boundary. Before it
    // maximize the expectation. After it choose separately for each face.
    auto& memo=fork[index(used)];
    if(used==memo.m)return memo.score;
    Value value{};
    if(!room())return value;
    Position s(*this,used,None);
    int sofar=utility(s);
    std::fill_n(value.face,K+1,static_cast<unsigned char>(sofar));
    value.shared=mass*sofar;
    if(s.groups<depth){
      bool seen=bool(used&piles);
      if(!seen){
        // Advance the first peek past unrelated non-clearing cards. Any
        // required earlier complete groups are enumerated below.
        for(Set p=piles;p&&!stop;p&=p-1){
          int i=F::firstBit(p);
          if(s.slot<6||s.held[g.suit[i]]==2)value.join(search(used|F::bit(i)),kinds);
        }
      }
      next(used,s,seen?0:piles,seen,[&](Set m,int extra){
        if(extra==None)value.join(search(m),kinds);
        else value.face[extra]=static_cast<unsigned char>(std::max<int>(value.face[extra],spent(m,extra)));
      });
      if(seen)value.shared=value.total(weights,kinds);
    }
    if(!stop)memo={used,value};
    return value;
  }
  Value choice(int first){
    if(first<0||first>=g.size||g.closure[first]!=F::bit(first)||
       (g.occupied==6&&g.bar[g.suit[first]]!=2))throw std::logic_error("illegal peek choice");
    return search(F::bit(first));
  }
};

struct PeekPolicy {
  int rule=0,start=3,width=4,horizon=3,paid=0,limit=2048,maximum=2,prior=0,protect=1;
  float gain=0;
  template<class Read>void configure(Read get){
    rule=get("STUDY_PEEK",0);start=get("STUDY_PEEK_FROM",3);width=get("STUDY_PEEK_TOP",4);
    horizon=get("STUDY_PEEK_DEPTH",3);paid=get("STUDY_PEEK_PAID",0);limit=get("STUDY_PEEK_WORK",2048);
    gain=get("STUDY_PEEK_GAIN",0)*.01f;maximum=get("STUDY_PEEK_STOCK",2);
    prior=get("STUDY_PEEK_PRIOR",0);protect=get("STUDY_PEEK_GUARD",1);
    if(rule<0||rule>5||start<0||start>6||width<2||width>32||horizon<1||horizon>4||
       paid<0||paid>16||limit<1||limit>100000||gain<0||gain>500||maximum<0||maximum>100||
       prior<0||prior>2||protect<0||protect>3)throw std::runtime_error("invalid peek options");
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,std::vector<float>& score)const{
    if(!rule||!gain||g.q.slot<start||g.q.group>maximum||g.n>Frontier::Capacity||legal.size()<2)return;
    Frontier f;
    if(!f.prepare(v,g,3,0))return;
    Peek::Set piles=0;
    for(int i=0;i<g.n;++i)if(v.lit[i]&&v.pile[i]>0&&f.closure[i]==Frontier::bit(i))piles|=Frontier::bit(i);
    if(!piles)return;
    int weight[K]{};
    for(int t=0;t<g.q.types;++t){
      int seen=g.q.took[t]+g.q.free[t]+g.q.dim[t];
      int least=(3-seen%3)%3;
      weight[t]=prior==1?std::max({least,1,16-seen}):prior==2?1+2*least:1;
    }
    std::vector<int> order(legal.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
    order.resize(std::min(width,int(order.size())));
    auto solver=std::make_unique<Peek>(f,piles,g.q.types,horizon,paid,limit,weight);
    Peek::Value eval[32];
    for(int h=0;h<int(order.size());++h){
      eval[h]=solver->choice(legal[order[h]]);
      if(solver->stop)return;
      if(!h&&paid==0&&eval[0].face[K]==8*horizon&&rule<=2)return;
    }
    auto value=[&](const Peek::Value& e){
      int expected=e.shared,known=e.face[K]*solver->mass,upper=e.total(weight,g.q.types);
      int gross=rule==1?expected:rule==2?expected-known:rule==3?known:
                rule==4?upper:expected-upper;
      return float(gross)/(8*solver->mass);
    };
    float base=value(eval[0]);
    for(int h=1;h<int(order.size());++h){
      if((protect&1)&&eval[h].face[K]<eval[0].face[K])continue;
      if((protect&2)&&eval[h].shared<eval[0].shared)continue;
      score[order[h]]+=gain*(value(eval[h])-base);
    }
  }
};
} // namespace lane
