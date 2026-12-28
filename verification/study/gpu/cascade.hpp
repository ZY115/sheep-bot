// Two successive unknown faces. Optimize at the actual information
// boundaries: before the first head, after X, and after the second head
// (which can itself be X). Neither face is available before it is exposed.
#pragma once
#include "peek.hpp"
#include <array>
namespace lane {
struct Cascade {
  using F=Frontier;
  using Mask=F::Set;
  using State=Peek::Position;
  using Unit=unsigned char;
  // Index types is the additional outcome "no new playable card".
  // It contributes probability but cannot be clicked or form a triple.
  using Line=std::array<Unit,K+1>;
  using Grid=std::array<Line,K+1>;
  using Conditional=std::array<int,K+1>;
  struct Law {
    int mass=512;
    struct Head {Conditional value[K+2]{};};
    std::unique_ptr<Head> data[F::Capacity];
    void check(Mask heads,int n) const {
      for(Mask h=heads;h;h&=h-1){
        auto& a=data[F::firstBit(h)];
        if(!a)throw std::logic_error("missing probe distribution");
        for(int x=0;x<n+2;++x){
          int total=0;
          for(int t=0;t<=n;++t){
            if(a->value[x][t]<0)throw std::logic_error("negative mass");
            total+=a->value[x][t];
          }
          if(total!=mass)throw std::logic_error("inconsistent probe mass");
        }
      }
    }
  };
  static constexpr int None=Peek::None;
  Peek p;
  Mask chains; // heads known to have >=2 cards underneath
  int types,depth,mass,roomBonus,reachBonus;
  const Law* law;
  int support;
  template<class T>struct Cell {Mask key;int a,b;T value;};
  Cell<Unit> done[1024]{};
  Cell<Line> single[512]{};
  Cell<Grid> both[64]{};
  Cell<int> empty[256]{},start[256]{};
  Cell<Conditional> seen[256]{};
  Cascade(const F& graph,Mask heads,Mask deep,int n,int h,int credit,int limit,const int* weights,
          int room=0,int reach=0,const Law* local=nullptr):p(graph,heads,n,h,credit,limit,weights),chains(deep),
          types(n),depth(h),mass(local?local->mass:p.mass),roomBonus(room),reachBonus(reach),
          law(local),support(types+int(local!=nullptr)){
    if(mass<1||mass>1024||room<0||room>4||reach<0||reach>64||(deep&~heads))
      throw std::logic_error("cascade settings");
    if(law)law->check(heads,n);
  }
  int reward(const State& s)const{
    return p.utility(s)+roomBonus*(6-s.slot)+(s.groups==depth?reachBonus:0);
  }
  template<class T,int size>Cell<T>& slot(Cell<T>(&array)[size],Mask m,int a=0,int b=0){
    return array[(Peek::index(m)^(a*61)^(b*251))&(size-1)];
  }
  bool legal(const State& s,int t)const{return s.slot<6||s.held[t]==2;}
  template<class T>int average(const T& r,Mask head,int first=-1)const{
    if(!head||(head&(head-1)))throw std::logic_error("ambiguous reveal");
    const int* weights=law?law->data[F::firstBit(head)]->value[first+1].data():p.weights;
    int z=0;
    for(int t=0;t<support;++t)z+=weights[t]*r[t];
    return z;
  }

  // Once both faces have been seen, any bonus card can be saved for
  // its own clear. A consumed face is encoded by its symbol, never by
  // a bit that could collide with one of the 64 visible board positions.
  int ordinary(Mask m,int a,int b){
    if(a>b)std::swap(a,b);
    auto& cache=slot(done,m,a,b);
    if(cache.key==m&&cache.a==a&&cache.b==b)return cache.value;
    if(!p.room())return 0;
    State s(p,m,a,b);
    int z=reward(s);
    if(s.groups<depth)p.next(m,s,0,false,[&](Mask v,int){
      z=std::max(z,ordinary(v,a,b));
    });
    if(!p.stop)cache={m,a,b,Unit(z)};
    return z;
  }
  // Known spent face a. Columns of r are the optimal scores for all
  // possible values of the extra available symbol.
  Line one(Mask m,int a){
    auto& cache=slot(single,m,a);
    if(cache.key==m&&cache.a==a)return cache.value;
    Line r{};
    if(!p.room())return r;
    State s(p,m,a);
    std::fill_n(r.begin(),support,Unit(reward(s)));
    if(s.groups<depth)p.next(m,s,0,true,[&](Mask v,int extra){
      if(extra!=None)r[extra]=std::max(r[extra],Unit(ordinary(v,a,extra)));
      else {
        auto child=one(v,a);
        for(int t=0;t<support;++t)r[t]=std::max(r[t],child[t]);
      }
    });
    if(!p.stop)cache={m,a,0,r};
    return r;
  }
  // Two extra cards available. A clear consumes 0, 1, or 2 of them.
  // 2 requires a matching pair, 1 restricts a row and its transpose.
  Grid two(Mask m){
    auto& cache=slot(both,m);
    if(cache.key==m)return cache.value;
    Grid r{};
    if(!p.room())return r;
    State s(p,m,None);
    for(int i=0;i<support;++i)std::fill_n(r[i].begin(),support,Unit(reward(s)));
    if(s.groups<depth)p.variants(m,s,0,2,[&](Mask v,int t,int required){
      if(required==2)r[t][t]=std::max(r[t][t],Unit(ordinary(v,t,t)));
      else if(required==1){
        auto child=one(v,t);
        for(int x=0;x<support;++x)r[x][t]=r[t][x]=std::max(r[t][x],child[x]);
      }else{
        auto child=two(v);
        for(int x=0;x<support;++x)for(int y=0;y<support;++y)r[x][y]=std::max(r[x][y],child[x][y]);
      }
    });
    if(!p.stop)cache={m,0,0,r};
    return r;
  }

  template<class Emit>void options(Mask m,const State& s,Emit use){
    for(Mask z=p.piles&~m;z&&!p.stop;z&=z-1){
      int i=F::firstBit(z);
      if(legal(s,p.g.suit[i]))use(m|F::bit(i));
    }
  }
  // X was the last card of a short pile and has been taken. Another
  // original pile can still reveal Y. Result scaled by sum(weights).
  int waiting(Mask m,int x){
    auto& cache=slot(empty,m,x);
    if(cache.key==m&&cache.a==x)return cache.value;
    if(!p.room())return 0;
    State s(p,m,x);
    int z=reward(s)*mass;
    if(s.groups<depth){
      options(m,s,[&](Mask v){z=std::max(z,average(one(v,x),v^m,x));});
      p.next(m,s,p.piles,false,[&](Mask v,int){z=std::max(z,waiting(v,x));});
    }
    if(!p.stop)cache={m,x,0,z};
    return z;
  }
  // X visible, Y unknown. Keep a different best action per X, but
  // integrate out Y before comparing any of these actions.
  Conditional after(Mask m){
    auto& cache=slot(seen,m);
    if(cache.key==m)return cache.value;
    Conditional r{};
    if(!p.room())return r;
    State s(p,m,None);
    std::fill_n(r.begin(),support,reward(s)*mass);
    if(s.groups<depth){
      for(int x=0;x<types&&!p.stop;++x)if(legal(s,x)){
        int best=(m&chains)?average(one(m,x),m&chains,x):waiting(m,x);
        r[x]=std::max(r[x],best);
      }
      options(m,s,[&](Mask v){
        auto grid=two(v);
        for(int x=0;x<support;++x)r[x]=std::max(r[x],average(grid[x],m^v,x));
      });
      p.next(m,s,p.piles,false,[&](Mask v,int){
        auto child=after(v);
        for(int x=0;x<support;++x)r[x]=std::max(r[x],child[x]);
      });
    }
    if(!p.stop)cache={m,0,0,r};
    return r;
  }
  int before(Mask m){
    auto& cache=slot(start,m);
    if(cache.key==m)return cache.value;
    if(!p.room())return 0;
    State s(p,m,None);
    int z=reward(s)*mass*mass;
    if(s.groups<depth){
      options(m,s,[&](Mask v){z=std::max(z,average(after(v),v^m));});
      p.next(m,s,p.piles,false,[&](Mask v,int){z=std::max(z,before(v));});
    }
    if(!p.stop)cache={m,0,0,z};
    return z;
  }
  struct Forecast {int known,expected;};
  Forecast choice(int i){
    if(i<0||i>=p.g.size||p.g.closure[i]!=F::bit(i)||
      (p.g.occupied==6&&p.g.bar[p.g.suit[i]]!=2))throw std::logic_error("illegal cascade start");
    Mask m=F::bit(i);
    int guaranteed=ordinary(m,None,None);
    int future=m&p.piles?average(after(m),m):before(m);
    if(!p.stop&&future<mass*mass*guaranteed)throw std::logic_error("lost visible line");
    return {guaranteed,future};
  }
};

struct SecondLook {
  int rule=0,depth=3,credit=0,room=0,bonus=0,limit=2048,top=4,start=3,stock=1,prior=0,guard=1;
  float gain=0;
  template<class Read>void configure(Read get){
    rule=get("STUDY_TWO",0);depth=get("STUDY_TWO_DEPTH",3);credit=get("STUDY_TWO_PAID",0);
    room=get("STUDY_TWO_ROOM",0);bonus=get("STUDY_TWO_BONUS",0);
    limit=get("STUDY_TWO_WORK",2048);top=get("STUDY_TWO_TOP",4);
    start=get("STUDY_TWO_FROM",3);stock=get("STUDY_TWO_STOCK",1);
    prior=get("STUDY_TWO_PRIOR",0);guard=get("STUDY_TWO_GUARD",1);
    gain=.01f*get("STUDY_TWO_GAIN",0);
    if(rule<0||rule>3||depth<1||depth>4||credit<0||credit>16||room<0||room>4||bonus<0||bonus>64||
       limit<1||limit>100000||top<2||top>64||start<0||start>6||stock<0||stock>20||
       prior<0||prior>2||guard<0||guard>3||gain<0||gain>500)
      throw std::runtime_error("bad two-reveal setting");
  }
  template<class Forecast>
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,std::vector<float>& logits,
             const Forecast& rates)const{
    if(!rule||!gain||g.q.slot<start||g.q.group>stock||g.n>Frontier::Capacity||legal.size()<2)return;
    Frontier f;
    if(!f.prepare(v,g,depth,0))return;
    Cascade::Mask heads=0,chains=0;
    for(int i=0;i<g.n;++i)if(v.lit[i]&&v.pile[i]>0&&f.closure[i]==Frontier::bit(i)){
      heads|=Frontier::bit(i);
      if(v.pile[i]>=2)chains|=Frontier::bit(i);
    }
    if(!heads&&(!rates.reader||!rates.center))return;
    int weights[K]{};
    for(int t=0;t<g.q.types;++t){
      int known=g.q.took[t]+g.q.free[t]+g.q.dim[t],floor=(3-known%3)%3;
      weights[t]=prior==1?std::max({1,floor,16-known}):prior==2?1+2*floor:1;
    }
    std::vector<int> rank(legal.size());
    std::iota(rank.begin(),rank.end(),0);
    std::stable_sort(rank.begin(),rank.end(),[&](int a,int b){return logits[a]>logits[b];});
    rank.resize(std::min(top,int(rank.size())));
    Cascade::Law law;
    if(rates.reader){
      std::vector<int> order;
      for(int j:rank)order.push_back(legal[j]);
      if(!rates.freeze(v,g,order,heads,law))return;
    }
    auto c=std::make_unique<Cascade>(f,heads,chains,g.q.types,depth,credit,limit,weights,room,bonus,
                                     rates.reader?&law:nullptr);
    std::array<Cascade::Forecast,64> stats;
    for(int j=0;j<int(rank.size());++j){
      stats[j]=c->choice(legal[rank[j]]);
      if(c->p.stop)return;
      if(!j&&!room&&!credit&&stats[0].known==8*depth+bonus&&guard)return;
    }
    auto value=[&](Cascade::Forecast z){
      int known=z.known*c->mass*c->mass;
      int y=rule==1?z.expected:rule==2?z.expected-known:known;
      return y/float(8*c->mass*c->mass);
    };
    float base=value(stats[0]);
    for(int j=1;j<int(rank.size());++j){
      if((guard&1)&&stats[j].known<stats[0].known)continue;
      if((guard&2)&&stats[j].expected<stats[0].expected)continue;
      float diff=value(stats[j])-base;
      if(diff>0)logits[rank[j]]+=gain*diff;
    }
  }
};
} // namespace lane
