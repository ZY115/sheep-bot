// Finite-scenario contingent decisions until the next clear. Each bit is a
// sampled completion. An action must be shared by every indistinguishable
// scenario. Only the positions and labels newly playable after it may fork
// the policy. Hidden tile identities and unrevealed geometry do not fork it.
#pragma once
#include <bit>
#include "core.hpp"
#include "deal.hpp"
namespace branch {
using namespace sheep;
using Mask=uint64_t;
constexpr Mask EVEN=0x5555555555555555ull;
inline Mask bit(int i){return Mask(1)<<i;}
inline int first(Mask m){return std::countr_zero(m);}
inline int count(Mask m){return std::popcount(m);}

struct Result {
  Mask oracle=0,fit=0,even=0,odd=0;
  static Result yes(Mask m){return {m,m,m,m};}
  void merge(const Result& b){
    // Disjoint observations can be combined, different actions under the
    // same observation cannot. Only the infeasible oracle uses this OR.
    oracle|=b.oracle;fit|=b.fit;even|=b.even;odd|=b.odd;
  }
  Mask heldOut() const{return (even&~EVEN)|(odd&EVEN);}
  double rate(double cv) const{return count(fit)*(1.-cv)+count(heldOut())*cv;}
};
struct PolicyChoice {
  Result best;
  int all=-1,left=-1,right=-1;
  void offer(const Result& a){
    best.oracle|=a.oracle;
    if(int n=count(a.fit);n>all)all=n,best.fit=a.fit;
    if(int n=count(a.even&EVEN);n>left)left=n,best.even=a.even;
    if(int n=count(a.odd&~EVEN);n>right)right=n,best.odd=a.odd;
  }
};

struct Panel {
  Mask open=0;
  int n=0,known=0,slot=0;
  uint8_t type[64]{},held[MAXT]{},free[MAXT]{};
  bool add(int t){
    if(n>=64||t<0||t>=MAXT)return false;
    ++free[t];type[n]=uint8_t(t);open|=bit(n++);
    known=std::max(known,t+1);
    return true;
  }
  void pick(int a){open&=~bit(a);++slot;++held[type[a]];--free[type[a]];}
  // Exact when using only the already playable tiles. With slack=1 a
  // foreign first move cannot prevent the known triple.
  bool visible(int slack=0)const{
    for(int t=0;t<known;++t)if(held[t]+free[t]>=3&&3-held[t]+slack<=CAP-slot)return true;
    return false;
  }
};
struct Event {
  std::array<int,3> face[6];
  int n=0;
  bool operator==(const Event& b)const{
    return n==b.n&&std::equal(face,face+n,b.face);
  }
};
struct World {
  const Guess* g=nullptr;
  int8_t kind[MAXN]{};
  int tile[64]{},path[CAP]{};
  // Previous visible actions supply the local name for newly seen kinds.
  bool play(const Panel& p,int root,int initial,int a,int depth,Event& event){
    const auto& b=g->b;
    const int physical=tile[a];
    path[depth]=physical;
    std::array<std::array<int,3>,6> added;
    int n=0;
    for(int child:b.under[physical]){
      bool open=true;
      for(auto parent:b.over[child]){
        int id=parent.id;
        if(g->s.gone[id]||id==physical)continue;
        if(std::find(path,path+depth,id)==path+depth){open=false;break;}
      }
      if(!open)continue;
      if(n>=6||p.n+n>=64)return false;
      auto loc=b.pos[child];added[n++]={loc.x,loc.y,child};
    }
    std::sort(added.begin(),added.begin()+n);
    int names=p.known;
    for(int k=0;k<n;++k){
      auto [x,y,id]=added[k];
      int t=kind[id];
      if(t<0||t>=MAXT)return false;
      if(t>=initial){
        int label=-1;
        for(int j=root;j<p.n;++j)if(kind[tile[j]]==t){label=p.type[j];break;}
        for(int j=0;j<k;++j)if(kind[added[j][2]]==t)label=event.face[j][2];
        t=label<0?names++:label;
      }
      if(t>=MAXT)return false;
      tile[p.n+k]=id;
      event.face[k]={x,y,t};
    }
    event.n=n;
    return true;
  }
};
struct Solver {
  std::vector<World> worlds;
  int work=0,limit=0,root=0,initial=0;
  bool overflow=false;
  explicit Solver(int n,int limit=160000):worlds(n),limit(limit){}
  // Stop at the first possible triple. Therefore no action beyond CAP-slot
  // ever needs to be explored. Action order for ties is public and fixed.
  Result best(const Panel& p,Mask members,int depth){
    if(p.visible())return Result::yes(members);
    if(p.slot>=CAP-1||!p.open)return {};
    PolicyChoice winner;
    for(int prefer=1;prefer>=0;--prefer){
      for(Mask m=p.open;m;m&=m-1){
        int a=first(m);
        if(int(p.held[p.type[a]]!=0)!=prefer)continue;
        winner.offer(move(p,members,a,depth));
        if(overflow)return {};
        if(winner.best.fit==members&&winner.best.even==members&&winner.best.odd==members)
          return winner.best;
      }
    }
    return winner.best;
  }
  Result move(const Panel& p,Mask members,int a,int depth){
    if(p.held[p.type[a]]==2)return Result::yes(members);
    if(p.slot>=CAP-1)return {};
    Panel after=p;
    after.pick(a);
    if(after.visible())return Result::yes(members);
    work+=count(members);
    if(work>limit||depth>=CAP){overflow=true;return {};}
    // At most 64 scenarios. Split on exact arrays, with no signature collisions.
    Event events[64];Mask groups[64];
    int n=0;
    for(Mask m=members;m;m&=m-1){
      const int w=first(m);
      Event& candidate=events[n];
      if(!worlds[w].play(p,root,initial,a,depth,candidate)){overflow=true;return {};}
      int j=0;
      while(j<n&&!(events[j]==candidate))++j;
      if(j==n)groups[n++]=0;
      groups[j]|=bit(w);
    }
    Result combined;
    for(int j=0;j<n;++j){
      Panel next=after;
      for(int k=0;k<events[j].n;++k)if(!next.add(events[j].face[k][2])){overflow=true;return {};}
      combined.merge(best(next,groups[j],depth+1));
      if(overflow)return {};
    }
    return combined;
  }
};

struct Risk {
  int samples=0,minimum=3,cap=160000;
  double weight=8.,cv=.5,gap=1.1;
  void read(){
    auto env=[](const char* name,int fallback){
      const char* value=std::getenv(name);return value?std::atoi(value):fallback;
    };
    samples=env("STUDY_WORLDS",0);minimum=env("STUDY_SLOT",3);
    cap=env("STUDY_BRANCH_LIMIT",160000);
    weight=env("STUDY_PRESSURE",8);cv=env("STUDY_FOLD",50)*.01;gap=env("STUDY_GAP",110)*.01;
    if(samples<0||samples>64||cap<1||cv<0||cv>1||minimum<1||minimum>5)
      throw std::runtime_error("invalid scenario budget");
  }
  void apply(const std::vector<Dealer>& table,const Policy& policy,const Budget& budget,
             std::vector<Candidate>& choices) const{
    if(!samples||choices.size()<2||table.empty()||!budget.blindMode||budget.afterItem)return;
    const auto& g=table.front().g;
    if(int(g.s.bar.size())<minimum||g.s.bar.size()>=CAP-1||g.s.mixed||g.s.held>=0||
       g.s.moves||g.s.undos||g.s.shuffles||table.front().base.nout)return;
    Panel p;
    for(int t:g.s.bar){++p.held[t];++p.slot;}
    for(int t=0;t<MAXT;++t)if(g.s.used[t]||p.held[t])p.known=t+1;
    for(int t:g.s.type)if(t!=UNKNOWN)p.known=std::max(p.known,t+1);
    int root[64],key[MAXN];std::fill_n(key,MAXN,-1);
    for(int a=0;a<int(g.lit.size());++a)if(g.lit[a]&&!g.s.gone[a]){
      if(p.n>=64||g.s.type[a]<0||p.held[g.s.type[a]]==2)return;
      root[p.n]=a;key[a]=p.n;
      if(!p.add(g.s.type[a]))return;
    }
    if(p.visible(1))return;
    for(auto& c:choices)if(c.tile<0||c.tile>=MAXN||key[c.tile]<0)return;
    Solver solver(samples,cap);
    solver.root=p.n;solver.initial=p.known;
    Rng r(7539937+budget.seed*5179ull);
    const size_t offset=r.below(int(table.size()));
    for(int w=0;w<samples;++w){
      const auto& provider=table[(offset+w)%table.size()];
      auto& world=solver.worlds[w];
      world.g=&provider.g;
      Sim sim(provider.g.b,policy);provider.deal(sim,r);
      if(sim.d.nopen!=p.n||sim.d.slot!=p.slot)return;
      for(int k=0;k<p.n;++k){
        int i=world.tile[k]=root[k];
        if(i>=sim.b.n||sim.d.where[i]<0||sim.d.where[i]>=p.n||sim.d.type[i]!=p.type[k])return;
      }
      std::memcpy(world.kind,sim.d.type,sim.b.n);
    }
    Mask members=samples==64?~Mask(0):bit(samples)-1;
    double rates[64],top=0;
    int n=0;
    for(auto& c:choices){
      auto value=solver.move(p,members,key[c.tile],0);
      if(solver.overflow)return;
      top=std::max(top,rates[n++]=value.rate(cv)/samples);
    }
    double mass=0;
    for(int i=0;i<n;++i){
      auto& c=choices[i];
      const double regret=top-rates[i];
      c.prior*=float(std::exp(-std::min(12.,weight*std::max(0.,regret))));
      if(regret>gap)c.prior*=.001f;
      mass+=c.prior;
    }
    if(mass>0)for(auto& c:choices)c.prior/=float(mass);
  }
};
inline Risk risk;
} // namespace branch
