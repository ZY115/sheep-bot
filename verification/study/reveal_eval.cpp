// Rerun the original fixed, model-independent exposure policy. Truth exists
// only inside grade(). Forecast every new face without assuming how many
// cards, at which coordinates or on which layers the real click uncovers.
#define main reference_entry
#include "../blind/reveal.cpp"
#undef main
#include "gpu/geometry.hpp"
#include <iostream>
#include <filesystem>
namespace {
static face::Density density;
struct Bundle {Mass old,net,blend;int support;};
Bundle evaluate(const View& v,int x,int known){
  const int k=std::max(15,known);
  Context c(v,k+1);
  auto old=frontier::predict(v,c,x,known);
  if(known>=face::T)return {old,old,old,0};
  Budget budget;budget.seed=v.past.size()+1;budget.rollouts=1;
  Law law; enableAdaptive(v,k,budget,law,BELIEF);
  std::vector<Tower> memory;
  Muse muse(v,budget.seed,1,&memory,law);
  const auto guesses=Blind::infer([&](const Law& a){return muse(8,a);},k,law,budget);
  Mass total{};
  int trials=0;
  for(auto& g:guesses){
    if(!bare(g,x))continue;
    auto set=face::collect(g,k);
    if(set.empty())continue;
    auto gone=g.s.gone;
    gone[x]=1;
    for(int j=0;j<g.b.n;++j){
      if(set[j].t>=0||gone[j]||g.b.pos[j].z>=g.b.pos[x].z||
         !Board::overlap(g.b.pos[j],g.b.pos[x]))continue;
      if(g.b.visible(j,gone)<SEEN||g.b.visible(j,g.s.gone)>=SEEN)continue;
      auto q=face::probabilities(density,set,j,k,known);
      for(int t=0;t<std::max(k,known+1);++t)total[std::min(t,known)]+=q[t];
      ++trials;
    }
  }
  Mass pred=old,mix=old;
  for(int t=0;t<=known;++t){
    if(trials)pred[t]=total[t]/trials;
    mix[t]=.5*(pred[t]+old[t]);
  }
  return {old,pred,mix,trials};
}
struct Results {
  int n=0,available=0,hit[3]{};
  double loss[3]{},brier[3]{};
  void grade(const Bundle& p,int t,int known){
    int j=0;
    n++;available+=p.support>0;
    for(auto& mass:{p.old,p.net,p.blend}){
      const double sum=std::accumulate(mass.begin(),mass.end(),0.);
      if(!(mass[t]>0&&mass[t]<=1.000001&&std::abs(sum-1.)<1.e-5))std::abort();
      hit[j]+=std::max_element(mass.begin(),mass.end())-mass.begin()==t;
      loss[j]-=std::log(mass[t]);
      for(int k=0;k<=known;++k)brier[j]+=std::pow(mass[k]-(k==t),2);
      ++j;
    }
  }
};
struct Stats {Results all,bright,pile;int attempts=0;};
Stats grade(const std::string& dir,int id){
  Level game; int tag; Pos p;
  std::ifstream file(dir+"/"+std::to_string(id)+".txt");
  while(file>>p.x>>p.y>>p.z>>tag){
    game.b.pos.push_back(p);game.type.push_back(tag);
  }
  if(game.type.empty()||!file.eof())std::abort();
  game.b.build();State s=fresh(game);
  Level clean;clean.b=game.b;
  std::array<int,MAXT> labels;labels.fill(-1);
  int known=0,n=game.b.n;
  Stats results{};
  for(int step=0;step<n;++step){
    for(int i=0;i<n;++i)if(s.type[i]==UNKNOWN&&game.b.visible(i,s.gone)>=SEEN){
      int& k=labels[game.type[i]];if(k<0)k=known++;
      s.type[i]=k;
    }
    clean.type=s.type;
    std::vector<int> ids;
    auto v=screen(clean,s,ids);
    int x=pick(v);if(x<0)break;
    const bool check=step%3==0;
    Bundle p{};
    if(check){p=evaluate(v,x,known);++results.attempts;}
    const int gone=ids[x];int m=int(s.bar.size());
    s.gone[gone]=1;s.bar.push_back(0);
    bool hit=insertBar(s.bar.data(),m,s.type[gone]);s.bar.resize(m);s.last=hit?-1:gone;
    if(!check)continue;
    for(int j=0;j<n;++j)if(s.type[j]==UNKNOWN&&game.b.visible(j,s.gone)>=SEEN){
      int t=labels[game.type[j]];if(t<0)t=known;
      results.all.grade(p,t,known);
      if(game.b.visible(j,s.gone)==1)results.bright.grade(p,t,known);
      if(v.pile[x]>0)results.pile.grade(p,t,known);
    }
  }
  return results;
}
}
int main(int argc,char**argv){
  if(argc!=6||!density.read(argv[4])||std::filesystem::exists(argv[3]))return 1;
  std::ifstream input(argv[2]);std::vector<int> ids;int id;
  while(input>>id)ids.push_back(id);
  if(ids.empty()||!input.eof())return 2;
  std::vector<Stats> tests(ids.size());
  share(std::stoi(argv[5]),int(ids.size()),[&](int j){tests[j]=grade(argv[1],ids[j]);});
  std::ofstream out(argv[3]);
  out<<"case,subset,checks,count,support";
  for(auto key:{"original","density","blend"})out<<','<<key<<"_hit,"<<key<<"_log,"<<key<<"_brier";
  out<<'\n'<<std::setprecision(12);
  int total=0,h[3]{};
  for(size_t i=0;i<ids.size();++i){
    const Stats& s=tests[i];
    total+=s.all.n;
    for(int j=0;j<3;++j)h[j]+=s.all.hit[j];
    for(auto r:{&s.all,&s.bright,&s.pile}){
      out<<ids[i]<<','<<(r==&s.all?"all":r==&s.bright?"bright":"pile")<<','<<s.attempts<<','<<r->n<<','<<r->available;
      for(int j=0;j<3;++j)out<<','<<r->hit[j]<<','<<r->loss[j]<<','<<r->brier[j];
      out<<'\n';
    }
  }
  std::cout<<total<<" exposures "<<h[0]<<" "<<h[1]<<" "<<h[2]<<std::endl;
  out.close();return out?0:3;
}
