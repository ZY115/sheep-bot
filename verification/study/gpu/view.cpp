// Generate reference surface features using the repository's actual screen()
// projection. Frame indices are translated back to the judge only after picking.
#include "screen.hpp"
#include "../survey.hpp"
#include "public.hpp"
#include "skyline.hpp"
#include "links.hpp"
#include "space.hpp"
#include "diverse.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace sheep;
struct Frame {
  int tile=-1;
  float x[lane::Features+lane::ProofFeatures+lane::A];
};
int main(int argc,char**argv){
  const bool links=argc==5&&std::string(argv[4])=="--links";
  const bool district=argc==5&&std::string(argv[4])=="--district";
  const bool capacity=district||argc==5&&std::string(argv[4])=="--capacity";
  const bool supply=argc==5&&std::string(argv[4])=="--supply";
  const bool tactical=links||capacity||supply||(argc==5&&std::string(argv[4])=="--tactical");
  const bool sky=tactical||(argc==5&&std::string(argv[4])=="--sky");
  if((argc!=4&&!sky)||std::filesystem::exists(argv[1]))return 1;
  int count=std::stoi(argv[2]);uint64_t seed=std::stoull(argv[3]);
  std::ofstream out(argv[1],std::ios::binary);
  int total=0;
  std::vector<Frame> frames(286);
  for(int i=0;i<count;++i){
    Rng r(seed+i);
    Level l=practice::diversified(r);
    Level visible;visible.b=l.b;
    auto s=fresh(l);
    frames.assign(286,Frame{});
    int n=0;
    while(n<l.b.n){
      const int mask=survey::permission(survey::profile(),i);
      if(mask){
        for(int u=0;u<l.b.n;++u)
          if(!s.gone[u]&&s.type[u]==UNKNOWN&&survey::revealed(l.b,u,s.gone,mask))s.type[u]=l.type[u];
      }else look(l,s);
      visible.type=s.type;
      std::vector<int> id;
      auto v=screen(visible,s,id);
      int names[MAXT],distinct=0;std::fill_n(names,MAXT,-1);
      auto known=[&](int& t){if(names[t]<0)names[t]=distinct++;t=names[t];};
      if(sky){
        for(int& t:v.type)known(t);
        for(int& t:v.pastType)known(t);
        for(int& t:v.bar)known(t);
      }
      lane::Public q;
      if(!q.read(v))break;
      lane::Skyline cards;
      if(sky&&!cards.read(v,std::max(15,distinct)))return 4;
      auto& f=frames[n];
      float best=-1.e20f;
      int act=-1;
      for(size_t k=0;k<v.lit.size();++k){
        float x[lane::Features+lane::ProofFeatures]={};
        if(!q.features(int(k),x,sky))continue;
        if(sky){
          std::vector<lane::Moments> rows;
          if(!cards.extract(v,{int(k)},rows))return 5;
          std::memcpy(x,rows[0].sum,sizeof rows[0].sum);
          if(tactical)lane::prospects(cards.q,cards.option[k],x+lane::Features);
        }
        const float score=x[27]+x[68]+4*x[54]+1.5f*x[72]+2*x[40]+x[17]+r.real();
        if(score>best){
          best=score;
          act=int(k);
          std::memcpy(f.x,x,sizeof x);
        }
      }
      if(act<0)return 2;
      if(district)cards.neighborhood(v,act,f.x+lane::Features+lane::ProofFeatures);
      if(supply)lane::Supply::describe(cards.q,cards.option[act],cards.topo,f.x+lane::Features);
      if(capacity){
        lane::Space space{};
        space.read(v,cards);
        space.describePick(act,f.x+lane::Features);
      }
      if(links){
        std::vector<int> legal;
        for(int k=0;k<int(v.lit.size());++k)
          if(v.lit[k]&&(v.bar.size()<6||cards.q.held[v.type[k]]==2))legal.push_back(k);
        // Only the verifier uses judge IDs to align attention columns.
        std::sort(legal.begin(),legal.end(),[&](int a,int b){return id[a]<id[b];});
        lane::Links pairs;
        if(!pairs.build(v,cards,legal))return 6;
        auto which=std::find(legal.begin(),legal.end(),act);
        if(which==legal.end())return 7;
        auto& row=pairs.edge[which-legal.begin()];
        std::copy(row.begin(),row.end(),f.x+lane::Features+lane::ProofFeatures);
      }
      int tile=f.tile=id[act],t=s.type[tile];
      s.gone[tile]=true;
      int len=int(s.bar.size());s.bar.push_back(0);
      s.last=insertBar(s.bar.data(),len,t)?-1:tile;
      if(len>=CAP)return 3;
      s.bar.resize(len);
      ++n;
    }
    total+=n;
    int columns=links?288:district?256:tactical?224:sky?lane::Features:lane::D;
    for(auto& f:frames)out.write(reinterpret_cast<char*>(&f),(columns+1)*4);
  }
  out.close();
  std::cout<<count<<" public projections, "<<total<<" active frames\n";
  return out?0:5;
}
