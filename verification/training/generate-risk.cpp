// 合成训练样本，无道具。每局只到第一次无路可走。下一段是否存活和通关作为监督标签。
#include <cstdio>
#include <cstdlib>
#include "screen.hpp"
#define FIT_THREAT 1
#include "threat.hpp"
using namespace sheep;
// 通过合法揭牌顺序缩短部分样本，再给剩余几何结构重新发牌。
// 这些样本仅用于训练，绝不计入验证集。
static void shorten(Level& l,Rng& r){
  const auto& b=l.b;
  const int goal=3*(11+r.below(46));
  if(b.n<=goal)return;
  std::vector<int> open;
  std::vector<int> count(b.blockers.begin(),b.blockers.end());
  for(int i=0;i<b.n;i++)if(!count[i])open.push_back(i);
  const double slope=2*r.real();
  for(int n=b.n;n>goal;--n){
    size_t pick=0;
    for(int t=0;t<4;t++){
      const size_t j=size_t(r.below(int(open.size())));
      if(!t||slope*b.height[open[j]]>slope*b.height[open[pick]]+6*r.real())pick=j;
    }
    const int x=open[pick];open[pick]=open.back();open.pop_back();count[x]=-1;
    for(int u:b.under[x])if(!--count[u])open.push_back(u);
  }
  Board newb;
  for(int i=0;i<b.n;i++)if(count[i]>=0)newb.pos.push_back(b.pos[i]);
  newb.build();l.b=std::move(newb);
}
static std::vector<int8_t> draw(const Board& b,int T,Rng& r){
  int n=b.n;
  std::vector<int> groups;
  std::vector<std::pair<double,int>> places,labels;
  for(int k=0;k<n/3;k++){
    groups.push_back(k%T);std::swap(groups[k],groups[r.below(k+1)]);
  }
  double spread=std::exp(1.+5.*r.real()),angle=r.real()*6.2831853;
  const double skew=.20*r.real();
  for(int i=0;i<n;i++){
    const auto& p=b.pos[i];
    const double height=b.height[i]+skew*(std::cos(angle)*p.x+std::sin(angle)*p.y);
    places.emplace_back(height+r.real(),i);
    labels.emplace_back(i+spread*(r.real()+r.real()-1.),groups[i/3]);
  }
  std::sort(places.begin(),places.end());
  std::sort(labels.begin(),labels.end());
  std::vector<int8_t> v(size_t(n),0);
  for(int i=0;i<n;i++)v[places[i].second]=int8_t(labels[i].second);
  return v;
}
int main(int argc,char** argv){
  if(argc!=3)return 1;
  const int reps=std::atoi(argv[1]);
  FILE* out=std::fopen(argv[2],"wb");
  if(!out)return 2;
  const auto p=Policy::tuned(),q=Policy::sorted();
  for(int i=0;i<reps;i++){
    Rng r{3103973121ull+uint64_t(i)};
    const int T=9+r.below(10),shape=r.below(10);
    Level l=makeShape(r,T,shape<6?daily:shape<8?modern:classic);
    if(r.below(3)==0)shorten(l,r);
    if(r.below(2))dealEven(l,r);
    else {auto v=draw(l.b,T,r);l.type.assign(v.begin(),v.end());}
    State s=fresh(l);
    look(l,s);Sim sim(l.b,r.below(2)?p:q);
    sim.load(s,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=T;
    std::vector<std::pair<int,Threat::Features>> path;
    while(!sim.done()){
      if(r.below(9)==0)path.emplace_back(sim.d.left,Threat::inputs(sim));
      int action;
      if(!sim.best(action))break;
      if(!sim.step(action))return 3;
    }
    for(auto& [then,x]:path){
      const float targets[]={float(i%10==9),float(sim.done()||then-sim.d.left>=36),float(sim.done()||then-sim.d.left>=72),float(sim.done())};
      if(std::fwrite(x.data(),sizeof(float),x.size(),out)!=x.size()||std::fwrite(targets,sizeof(float),4,out)!=4)return 4;
    }
    if((i+1)%5000==0)std::printf("%d\n",i+1),std::fflush(stdout);
  }
  std::fclose(out);
  return 0;
}
