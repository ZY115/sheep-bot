// Maximize the probability of reaching the *next* triple using known
// cards and a bounded sequence of public blind-pile openings. Starts only
// if no such triple is possible without new information on this graph.
#pragma once
#include "frontier.hpp"
#include <array>
#include <stdexcept>
namespace lane {
struct LastDraw {
  using F=Frontier;
  using Bits=F::Set;
  using Mass=std::int64_t;
  static constexpr int MaxHeads=6;
  struct Top {int tile=-1,kind=0,left=0;};
  struct State {
    Bits used=0;
    int held[K]{},extra[K]{};
    Top pile[MaxHeads]{};
  };
  const F& g;
  int n,colors;
  int weight[K]{},same=0,total=0;
  int premium=0,base=1;
  Mass power[4]{1};
  State start;
  // A repeated symbol may get an extra, fixed mass on a given pile.
  LastDraw(const F& graph,int kinds,int heads,const Top* list,const int* rates,int repeat=0,int bonus=0):
              g(graph),n(heads),colors(kinds),same(repeat){
    if(bonus<0||bonus>1000)throw std::logic_error("invalid space premium");
    premium=bonus;
    if(premium)base=100;
    if(n<1||n>MaxHeads||colors<=0||colors>K||repeat<0||g.occupied<3||g.occupied>5)
      throw std::logic_error("draw specification");
    for(int i=0;i<colors;++i){
      if(rates[i]<0||rates[i]>10000)throw std::logic_error("negative draw mass");
      weight[i]=rates[i];total+=weight[i];
      start.held[i]=g.bar[i];
    }
    if(!total||same>10000)throw std::logic_error("draw mass");
    total+=same;
    if((premium&&total>100000)||total>1000000)throw std::logic_error("draw overflow");
    for(int i=1;i<=3;++i)power[i]=power[i-1]*total;
    Bits marked=0;
    for(int j=0;j<n;++j){
      const auto& h=list[j];
      if(h.left<=0||h.tile<0||h.tile>=g.size||h.kind<0||h.kind>=colors||
         h.kind!=g.suit[h.tile]||g.closure[h.tile]!=F::bit(h.tile)||(marked&F::bit(h.tile)))
        throw std::logic_error("draw heads");
      marked|=F::bit(h.tile);start.pile[j]=h;
    }
  }
  // By induction all paths from here to a next clear MUST use the
  // freshly revealed x. Its preceding tap cannot itself have created a
  // known solution. There are at most two other clicks left.
  bool finishes(const State& s,int x,int room)const{
    const int missing=2-s.held[x];
    if(!missing)return true;
    if(missing>=room)return false;
    int count=s.extra[x];
    if(count>=missing)return true;
    for(Bits a=g.color[x]&~s.used;a;a&=a-1){
      Bits prerequisites=g.closure[F::firstBit(a)]&~s.used;
      if(F::count(prerequisites)==1){
        if(++count>=missing)return true;
      }else if(room==3&&F::count(prerequisites)==2&&
               (missing==1||!(prerequisites&~g.color[x])))return true;
    }
    return false;
  }
  // A previously available three-click finish may still fit after
  // opening a second pile. Test that fallback independently of the
  // freshly revealed face. No old hit in one click is possible here.
  bool retained(const State& s)const{
    for(int k=0;k<colors;++k){
      if(!s.held[k])continue;
      int count=s.held[k]+s.extra[k];
      if(count>=3)return true;
      for(Bits a=g.color[k]&~s.used;a;a&=a-1){
        Bits z=g.closure[F::firstBit(a)]&~s.used;
        if(F::count(z)==1){if(++count>=3)return true;}
        else if(F::count(z)==2&&(s.held[k]==2||!(z&~g.color[k])))return true;
      }
    }
    return false;
  }
  Mass best(const State& s,int room,bool slow=false)const{
    if(room<2)return 0;
    Mass opt=0;
    for(int j=0;j<n;++j)if(s.pile[j].left>0)
      opt=std::max(opt,open(s,room,j,slow));
    return opt;
  }
  Mass open(State s,int room,int j,bool slow=false)const{
    auto& h=s.pile[j];
    const int old=h.kind;
    if(h.left<=0||room<2||room>4||s.held[old]>=2)
      throw std::logic_error("non-drawable pile or earlier clear");
    if(h.tile>=0){s.used|=F::bit(h.tile);h.tile=-1;}
    else if(--s.extra[old]<0)throw std::logic_error("unobserved top");
    ++s.held[old];--h.left;
    const bool fallback=slow&&retained(s);
    Mass value=0;
    for(int x=0;x<colors;++x){
      const int mass=weight[x]+(x==old?same:0);
      if(!mass)continue;
      bool done=fallback||finishes(s,x,room-1);
      int length=room-1;
      if(done&&premium){
        // With at most three slots left, only a three-click finish
        // can be improved by opening a further pile. An immediate or
        // two-click finish dominates every unopened alternative.
        if(s.held[x]==2)length=1;
        else if(room==4&&finishes(s,x,2))length=2;
      }
      Mass result=done?(base+premium*(room-1-length))*power[room-2]:0;
      if(room>2&&(!done||(premium&&length==3))){
        ++s.extra[x];h.kind=x;
        result=std::max(result,best(s,room-1,done));
        --s.extra[x];
      }
      value+=mass*result;
    }
    return value;
  }
  // This public model has no other sources of information. If a line
  // uses a non-revealing move first, postpone it until the next draw.
  // A known solution was already excluded, so such a draw must exist.
  Mass score(int j)const{return open(start,7-g.occupied,j);}
  Mass denominator()const{return base*power[6-g.occupied];}
};

struct DrawPolicy {
  int mode=0,from=3,margin=0,flags=0,premium=0;
  template<class Get>void configure(Get get){
    mode=get("STUDY_DRAW",0);
    from=get("STUDY_DRAW_FROM",3);
    margin=get("STUDY_DRAW_MARGIN",0);
    flags=get("STUDY_DRAW_FLAGS",0);
    premium=get("STUDY_DRAW_BONUS",0);
    if(premium<0||premium>1000)throw std::logic_error("draw bonus out of range");
    if(mode<0||mode>6||from<3||from>5||margin<0||margin>10000||flags<0||flags>31)
      throw std::logic_error("invalid last-draw policy");
  }
  using D=LastDraw;
  using F=Frontier;
  // Return a proposal, never an instruction for a yet-unobserved tap.
  int pick(const View& v,const Skyline& sky,const std::vector<int>& legal,
           const std::vector<float>& logits)const{
    const auto& q=sky.q;
    if(!mode||q.hit||q.slot<from||q.slot>5||legal.size()<2||sky.n>F::Capacity)return -1;
    int current=int(std::max_element(logits.begin(),logits.end())-logits.begin());
    // This test is prospective: use the tray before opening either
    // pile. Do not infer the counterpart from the next observation.
    if((flags&16)&&!q.held[v.type[legal[current]]])return -1;
    D::Top list[D::MaxHeads];
    int rows[D::MaxHeads],n=0,old=-1;
    for(int j=0;j<int(legal.size());++j){
      int i=legal[j];
      if(v.pile[i]<1)continue;
      if(n==D::MaxHeads)return -1;
      rows[n]=j;
      list[n]={i,v.type[i],(flags&2)?1:(flags&4)?3:std::min(3,v.pile[i])};
      if(current==j)old=n;
      ++n;
    }
    if(!n||(old>=0&&n<2)||(old<0&&!(flags&1)))return -1;
    F graph;
    if(!graph.prepare(v,sky,1,1)||graph.enabled!=~D::Bits(0)>>(F::Capacity-graph.size))return -1;
    int known=graph.solve(0,graph.occupied,1);
    if(!known||graph.exhausted||known>=8)return -1;
    int w[K]{};
    for(int t=0;t<q.types;++t){
      int seen=q.took[t]+q.free[t]+q.dim[t];
      int need=(3-seen%3)%3;
      w[t]=mode==2?std::max({1,need,16-seen}):mode==3?1+2*need:
           mode==6?std::max({2,need,18-seen}):1;
    }
    int repeat=mode==4?1:mode==5?3:mode==6?6:0;
    D draw(graph,q.types,n,list,w,repeat,premium);
    D::Mass ref=0,best=-1;
    int target=-1;
    for(int j=0;j<n;++j){
      auto score=draw.score(j);
      if(j==old)ref=score;
      if(score>best||(score==best&&logits[rows[j]]>logits[target])){
        target=rows[j];best=score;
      }
    }
    if(target==current||best<=ref||(best-ref)*10000<=draw.denominator()*margin)return -1;
    if((flags&8)&&old>=0&&q.free[v.type[legal[target]]]<=q.free[v.type[legal[current]]])return -1;
    return target;
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             std::vector<float>& logits)const{
    int target=pick(v,g,legal,logits);
    if(target<0)return;
    float value=*std::max_element(logits.begin(),logits.end());
    logits[target]=value+.001f;
  }
};
} // namespace lane
