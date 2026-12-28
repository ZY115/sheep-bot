// Mirror the surface actor using only a View. All hidden positions, deck
// indices, generator labels and counts outside that view are unavailable.
#pragma once
#include "player.hpp"
#include "surface.h"
#include "guess.hpp"

namespace lane {
struct Public {
  Stats facts{};
  std::vector<Action> options;
  std::vector<Surface> place;
  int past=0;
  bool read(const View& v){
    const int n=int(v.pos.size());
    if(!n||v.bar.size()>=CAP||v.moves||v.shuffles||v.undos||v.mixed||v.held>=0||
       v.type.size()!=v.pos.size()||v.lit.size()!=v.pos.size()||v.pile.size()!=v.pos.size()||
       std::any_of(v.out.begin(),v.out.end(),[](int k){return k!=0;}))return false;
    for(int t:v.bar){
      if(t<0||t>=K||++facts.held[t]>2)return false;
      ++facts.slot;
    }
    past=int(v.pastType.size());
    for(int t:v.pastType){
      if(t<0||t>=K)return false;
      ++facts.took[t];
    }
    options.resize(n);place.resize(n);
    for(int i=0;i<n;++i)if(v.lit[i]){
      const int t=v.type[i];
      if(t<0||t>=K||i==v.held)return false;
      auto p=v.pos[i];
      place[i]={p.x,p.y,std::max(1,-p.z),v.pile[i]};
      auto& a=options[i];
      a.type=t;a.h=place[i].estimate();
      facts.h=std::max(facts.h,a.h);facts.tall[t]=std::max(facts.tall[t],a.h);
      ++facts.free[t];++facts.open;
    }
    for(int i=0;i<n;++i)if(!v.lit[i]){
      const int t=v.type[i];if(t<0||t>=K)continue;
      int parent[6],m=0;
      bool reliable=true;
      for(int j=0;j<n;++j)if(v.pos[j].z>v.pos[i].z && Board::overlap(v.pos[j],v.pos[i])){
        if(!v.lit[j]||m>=6){reliable=false;break;}
        parent[m++]=j;
      }
      if(!reliable||!m)continue;
      ++facts.dim[t];++facts.known;
      if(m==1)++facts.near[t];
      for(int k=0;k<m;++k){
        auto& a=options[parent[k]];
        if(a.n>=6)continue;
        int j=a.n++;
        a.blockers[j]=m;a.visible[j]=1;a.label[j]=t;a.childH[j]=0;
      }
    }
    for(int t=0;t<K;++t){
      int c=facts.held[t],f=facts.free[t],p=facts.dim[t];
      facts.hit+=c==2&&f;facts.pairs+=c==2;
      if(c+f>=3){++facts.group;facts.can+=c;}else facts.loose+=c;
      if(c+f+p<3)facts.locked+=c;else ++facts.could;
    }
    Surface::geometry(facts);
    return facts.open&&(facts.hit||facts.slot<6);
  }
  bool features(int i,float* x,bool relaxed=false) const{
    if(i<0||i>=int(options.size())||!options[i].h)return false;
    Action a=options[i];
    if(facts.hit&&(!relaxed||facts.slot>=6)&&facts.held[a.type]!=2)return false;
    place[i].encode(facts,a,x);
    return true;
  }
};
} // namespace lane
