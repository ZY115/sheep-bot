// A tile is indispensable for d triples iff it belongs to EVERY feasible
// d-clear prefix for our first action. Only the recognized graph is used.
// Losing any other single tile (and hence its descendants) is survivable
// to that horizon on this graph. This is not a whole-game guarantee.
#pragma once
#include "space.hpp"
#include <stdexcept>
namespace lane {
struct Bottlenecks : Capacity {
  Bits critical[3][Width]{},support[3]{};
  int work=0;
  void keep(int h,Bits offers,Bits need) {
    Bits old=support[h];
    for(Bits m=offers;m;m&=m-1){
      int i=first(m);
      Bits used=need|bit(i);
      if(old&bit(i))critical[h][i]&=used;
      else critical[h][i]=used;
    }
    support[h]|=offers;
  }
  bool evaluate(const Frontier& f,int horizon,int maxWork){
    if(horizon<1||horizon>3||f.size>Width)return false;
    const int room=7-f.occupied;
    for(int i=0;i<f.size;++i){
      closure[i]=f.closure[i];
      if(closure[i]==bit(i)&&(room>=2||f.bar[f.suit[i]]==2))legal|=bit(i);
    }
    if(!legal)return false;
    // Do not use the bright-stock shortcut. It establishes existence,
    // but can miss successful routes that avoid particular bright tiles.
    for(int t=0;t<K;++t){
      color[t]=f.color[t];
      enumerate(t,f.bar[t],room);
      if(num>Limit)return false;
    }
    for(int i=0;i<num;++i){
      const Pack& a=records[i];
      if(!a.initial)continue;
      Allowed x=open(a,room);
      if(!x.free)continue;
      keep(0,x.free,a.need);
      if(horizon<2)continue;
      for(int j=0;j<num;++j){
        if(++work>maxWork)return false;
        const Pack& b=records[j];
        if(!b.accepts(a.initial)||(a.goal&b.goal))continue;
        Bits need=a.need|b.need;
        Allowed y=x.next(need,room+3-count(need));
        if(!y.free)continue;
        keep(1,y.free,need);
        if(horizon<3)continue;
        Bits goal=a.goal|b.goal;
        unsigned colors=a.initial|b.initial|b.repeat;
        for(int u=0;u<num;++u){
          if(++work>maxWork)return false;
          const Pack& c=records[u];
          if(!c.accepts(colors)||(goal&c.goal))continue;
          Bits use=need|c.need;
          Allowed z=y.next(use,room+6-count(use));
          if(z.free)keep(2,z.free,use);
        }
      }
    }
    return true;
  }
};

struct OptionsPolicy {
  using Core=Bottlenecks;
  using Bits=Core::Bits;
  int scope=0,depth=3,begin=3,flags=0,nodes=8192,price=0;
  template<class Get>void configure(Get get){
    price=get("STUDY_ROUTE_PRICE",0);
    scope=get("STUDY_ROUTE_SCOPE",0);
    depth=get("STUDY_ROUTE_DEPTH",3);
    begin=get("STUDY_ROUTE_FROM",3);
    flags=get("STUDY_ROUTE_FLAGS",0);
    nodes=get("STUDY_ROUTE_WORK",8192);
    if(price<0||price>20000||scope<0||scope>5||depth<1||depth>3||begin<0||begin>6||
       flags<0||flags>63||nodes<1||nodes>1000000)throw std::invalid_argument("invalid route options");
  }

  int value(const Core& c,int old,int step,Bits mask)const{
    if(step==old)return 0;
    // An unavailable horizon is never considered to be successful with
    // zero dependencies. Preserve the present best's attained horizon.
    int gain=0;
    for(int h=depth-1;h>=0;--h){
      if(!(c.support[h]&Core::bit(old)))continue;
      if(!(c.support[h]&Core::bit(step)))return 0;
      Bits base=c.critical[h][old]&mask,alt=c.critical[h][step]&mask;
      if((flags&1)&&(alt&~base))return 0;
      int diff=Core::count(base)-Core::count(alt);
      if((flags&2)&&diff<0)return 0;
      if(flags&8)diff=int(bool(base))-int(bool(alt));
      gain+=diff;
      if(flags&4)break;
    }
    return gain>0?(flags&16?1:gain):0;
  }
  void apply(const View& v,const Skyline& sky,const std::vector<int>& legal,std::vector<float>& score)const{
    if(!price||sky.n>Core::Width||sky.q.slot<begin||legal.size()<2)return;
    if(scope==0&&sky.q.group>=depth&&sky.q.slot<=3)return;
    Frontier f;
    if(!f.prepare(v,sky,depth,0))return;
    Bits mask=0;
    for(int j=0;j<f.size;++j)if(f.closure[j]){
      bool in=scope==0?!v.lit[j]:scope==1?true:scope==2?v.lit[j]:
              scope==3?v.pile[j]>0:scope==4?f.bar[f.suit[j]]!=0:
              !v.lit[j]&&Core::count(f.closure[j])>2;
      if(in)mask|=Core::bit(j);
    }
    if(!mask)return;
    Core c{};
    if(!c.evaluate(f,depth,nodes))return;
    int k=int(std::max_element(score.begin(),score.end())-score.begin()),old=legal[k];
    for(int i:legal)if(!(c.legal&Core::bit(i)))return;
    for(int j=0;j<int(legal.size());++j)if(j!=k){
      int step=legal[j];
      if((flags&32)&&v.type[old]!=v.type[step])continue;
      int gain=value(c,old,step,mask);
      if(gain)score[j]+=float(gain)*(price*.001f);
    }
  }
};
} // namespace lane
