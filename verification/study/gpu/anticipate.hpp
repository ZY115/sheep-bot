// Public one-step forecasts. All experts report the SAME event and are
// scored on the SAME reveal. Weights are private to one playthrough.
#pragma once
#include "skyline.hpp"
#include "context.hpp"
#include <stdexcept>
namespace anticipate {
using namespace sheep;
using P=std::array<double,MAXT+1>;
enum Model { Uniform,Front,Inventory,Mod,Layer,Window,Walk,Mirror,Region,Pair,
             Static,Online,Count };
constexpr const char* names[Count]={"uniform","existing","inventory","mod3","layer","window",
                                     "walk","mirror","region","pair","static","online"};
struct Forecast {
  std::array<P,Count> prob{};
  int known;
  bool pile;
  std::array<bool,MAXT+1> needed{};
  int held=0;
  double value(int model)const{
    double sum=0;
    for(int t=0;t<known;++t)if(needed[t])sum+=prob[model][t];
    return sum;
  }
  void check()const{
    for(int k=0;k<Count;++k){
      double sum=0;
      for(int t=0;t<=known;++t){
        double p=prob[k][t];
        if(!(p>0&&p<=1.0000001))throw std::logic_error("bad probability");
        sum+=p;
      }
      if(std::abs(sum-1)>1e-6)throw std::logic_error("not normalized");
    }
  }
};
struct Belief {
  using Weights=std::array<double,Static>;
  static constexpr Weights initial={.02,.36,.12,.06,.11,.11,.06,.04,.06,.06};
  Weights common=initial,special[2]={initial,initial};
  int seen=0;
  Forecast before(const View& v,const Context& c,const lane::Skyline& g,int x,const P& frontier)const{
    Forecast f;
    const int known=f.known=c.distinct;
    f.pile=v.pile[x]>0;
    if(!known||known>=MAXT||!v.lit[x]||c.types<=known)throw std::logic_error("invalid forecast");
    const int h=std::max(1,g.height[x]-1),d=g.depth[x]+1;
    int suits=std::max(known,15);
    const double newMass=std::max(.03,double(suits-known));
    // The index 'known' pools ALL unseen labels. No renumbering after a
    // reveal is allowed to change the probability that it was new.
    auto& p=f.prob;
    p[Front]=frontier;
    const Pos a=v.pos[x];
    struct Point {
      double layer=0,band=0,walk=0,mirror=0,local=0,depth=0;
      int focus=0;
    };
    Point scores[MAXT]{};
    for(int j=0;j<g.m;++j){
      const int k=c.points[j].t;
      auto& r=scores[k];
      auto b=g.place[j];
      int dz=std::abs(g.height[j]-h),dd=std::abs(g.depth[j]-d);
      int dx=std::abs(b.x-a.x),dy=std::abs(b.y-a.y);
      int folded=std::abs(b.x+a.x-56);
      double near=1./(1.+.55*dz*dz);
      r.layer+=dz==0?1.:.05*near;
      r.band+=near;
      r.depth+=1./(1.+.6*dd*dd);
      r.walk+=near/(1.+(dx*dx+4*dy*dy)/92.);
      r.mirror+=near/(1.+(std::min(dx*dx,folded*folded)+4*dy*dy)/86.);
      r.local+=1./(1.+(dx*dx+dy*dy)/64.+.65*dz*dz);
      r.focus+=dz<=1;
    }
    for(int t=0;t<=known;++t){
      const bool old=t!=known;
      int n=old?c.count[t]:0;
      if(old&&!n)throw std::logic_error("sparse labels");
      auto& r=scores[t];
      const int mod=(3-n%3)%3;
      const double u=old?1.:newMass;
      const double level=std::max(15.,std::ceil((g.q.left+int(v.past.size()))/(3.*suits))*3.);
      const double room=.15+mod+std::max(0.,level-n-mod);
      p[Uniform][t]=old?1.:c.types-known;
      p[Inventory][t]=u*room;
      p[Mod][t]=u*(.4+mod);
      const double base=u*(.07+.0035*room);
      const double more=mod==0?.37:1.;
      p[Layer][t]=base+more*r.layer;
      p[Window][t]=base+more*(.72*r.band+.14*r.depth);
      p[Walk][t]=.58*base+more*r.walk;
      p[Mirror][t]=.68*base+more*r.mirror;
      p[Region][t]=.44*base+more*r.local;
      p[Pair][t]=.7*base+(.04+mod)*(.07+r.band/(1.+.35*r.focus));
      // A pair in the post-action bar with no already-bright third.
      if(old){
        int held=(g.q.held[t]+(v.type[x]==t))%3;
        int bright=g.q.free[t]-(v.type[x]==t);
        for(int j=0;j<g.option[x].n;++j){
          const auto& o=g.option[x];
          if(o.blockers[j]==1&&o.visible[j]&&o.label[j]==t)++bright;
        }
        f.needed[t]=held==2&&!bright;
        f.held+=int(f.needed[t]);
      }
    }
    for(int k=0;k<Static;++k){
      double sum=std::accumulate(p[k].begin(),p[k].begin()+known+1,0.);
      const double adaptive=.75*common[k]+.25*special[f.pile][k];
      for(int t=0;t<=known;++t){
        double mass=p[k][t]/=sum;
        p[Static][t]+=initial[k]*mass;p[Online][t]+=adaptive*mass;
      }
    }
    f.check();return f;
  }
  void learn(const Forecast& f,int label){
    if(label<0||label>f.known)throw std::logic_error("bad reveal");
    auto update=[&](Weights& w,double rate,double share){
      double total=0;
      for(int k=0;k<Static;++k)total+=(w[k]*=std::pow(f.prob[k][label],rate));
      for(int k=0;k<Static;++k)w[k]=(1.-share)*w[k]/total+share*initial[k];
    };
    update(common,.60,.019);
    update(special[f.pile],.48,.037);
    ++seen;
  }
};
} // namespace anticipate
