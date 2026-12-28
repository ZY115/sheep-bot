// Offline training data. A pair shares the deal and visible prefix; both
// continuations use the same policy. No future label is an input to the net.
#include "screen.hpp"
#include "net.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
using namespace sheep;

namespace {
Level trainingBoard(Rng& r) {
  const int t=r.below(3)?15:10+r.below(8);
  const int shape=r.below(10);
  auto l=makeShape(r,t,shape<7?daily:shape<9?modern:classic);
  const int distribution=r.below(12);
  if(distribution<3)dealEven(l,r);
  else if(distribution==3)dealOther(l,r,"two",0);
  else if(distribution<6)dealReal(l,r,5+35*r.real());
  else if(distribution==6)dealOther(l,r,"seg",20+55*r.real());
  else if(distribution==7)dealOther(l,r,"noise",.12+.45*r.real());
  else if(distribution<10)dealOther(l,r,"all",3+34*r.real());
  else {
    // Spatial clusters with varying slopes. Neither slopes nor distribution
    // index are stored as input features.
    const double ax=(r.real()-.5)*.48,ay=(r.real()-.5)*.48;
    std::vector<std::pair<double,int>> order,bag;
    std::vector<int> groups;
    for(int j=0;j<l.b.n/3;++j){
      groups.push_back(j%t);
      std::swap(groups.back(),groups[r.below(j+1)]);
    }
    double scale=4+18*r.real();
    l.type.resize(l.b.n);
    for(int i=0;i<l.b.n;++i){
      auto p=l.b.pos[i];
      order.emplace_back(-l.b.height[i]+ax*p.x+ay*p.y+r.real(),i);
      double z=std::sqrt(-2*std::log(r.real()+1e-12));
      bag.emplace_back(i+scale*z*std::cos(6.283185307*r.real()),groups[i/3]);
    }
    std::sort(order.begin(),order.end());std::sort(bag.begin(),bag.end());
    for(int i=0;i<l.b.n;++i)l.type[order[i].second]=bag[i].second;
  }
  return l;
}

struct Choices {
  int ids[MAXN],n=0,best=0;
  float score[MAXN];
  Choices(Sim& s,Eye& e) {
    Eye::legal(s,s.kinds,[&](int i){ids[n++]=i;});
    if(n<2)return;
    e.look(s);
    for(int i=0;i<n;++i){
      float y[Net::OUT];e.value(s,ids[i],y);score[i]=y[0];
      if(score[i]>score[best])best=i;
    }
  }
  int pick(Rng& r,float temp,int skip=-1) const {
    double u=-1e20;int j=-1;
    for(int k=0;k<n;k++)if(k!=skip){
      const double x=score[k]-temp*std::log(-std::log(std::max(1e-15,r.real())));
      if(x>u)u=x,j=k;
    }
    return j;
  }
};
int finish(Sim& s,Eye& eye,int first) {
  if(!s.dryStep(first))std::abort();
  while(!s.done()){
    if(s.openFinish())return 0;
    Choices c(s,eye);
    if(!c.n)return s.d.left;
    if(!s.dryStep(c.ids[c.best]))std::abort();
  }
  if(s.d.slot)std::abort();
  return 0;
}

struct Example {
  uint32_t game;
  uint16_t left,remain,n,option;
};
static_assert(sizeof(Example)==12);

struct Data {
  std::vector<Example> idx;
  std::vector<int16_t> ids;
  int wins=0;
  void store(int game,int left,int remain,const Rows& rows,int option) {
    idx.push_back({uint32_t(game),uint16_t(left),uint16_t(remain),uint16_t(rows.n),uint16_t(option)});
    ids.insert(ids.end(),rows.id,rows.id+rows.n);
  }
  void play(int game,const Net& policy,uint64_t seed,int gap) {
    Rng r(seed);
    auto l=trainingBoard(r);
    State start=fresh(l);look(l,start);
    Sim s(l.b,Policy::tuned());
    s.load(start,std::vector<int8_t>(l.type.begin(),l.type.end()));s.kinds=l.types;
    Eye eye(&policy,l.b,l.types);
    Eye future(&policy,l.b,l.types);
    const bool explore=!r.below(4);
    while(!s.done()){
      Choices c(s,eye);
      if(!c.n)break;
      int action=c.best;
      if(c.n>=2){
        if(explore && !r.below(4))action=c.pick(r,.13f);
        if(!r.below(gap)){
          // Restore before each branch and before proceeding on the original path.
          auto before=s.d;
          int other=c.pick(r,r.below(4)?.26f:1.2f,action);
          if(other<0)std::abort();
          for(int a:{action,other}){
            Rows rows;eye.after(s,c.ids[a],rows);
            auto remain=finish(s,future,c.ids[a]);
            store(game,before.left,remain,rows,a==action?0:1);
            s.d=before;
          }
        }
      }
      if(!s.dryStep(c.ids[action]))std::abort();
    }
    wins+=s.done() && !s.d.slot;
  }
};
}
int main(int argc,char**argv){
  if(argc!=7){std::cerr<<"duels net.bin new_dir games seed interval threads\n";return 2;}
  auto net=std::make_unique<Net>();
  if(!net->load(argv[1]))return 3;
  const int games=std::stoi(argv[3]),gap=std::stoi(argv[5]),jobs=std::stoi(argv[6]);
  const auto seed=std::stoull(argv[4]);
  std::filesystem::path out(argv[2]);
  if(games<1||gap<1||jobs<1||jobs>32||!std::filesystem::create_directories(out))return 4;
  std::ofstream idx(out/"pairs.dat",std::ios::binary),ids(out/"rows.dat",std::ios::binary);
  auto t=std::chrono::steady_clock::now();
  int wins=0;size_t examples=0;
  // Merge in game order. Results are independent of the number of workers.
  for(int first=0;first<games;first+=512){
    const int n=std::min(games-first,512);
    std::vector<Data> batch(n);
    share(jobs,n,[&](int i){batch[i].play(first+i,*net,seed+first+i,gap);});
    for(auto& d:batch){
      wins+=d.wins;examples+=d.idx.size();
      idx.write(reinterpret_cast<char*>(d.idx.data()),d.idx.size()*sizeof(Example));
      ids.write(reinterpret_cast<char*>(d.ids.data()),d.ids.size()*sizeof(int16_t));
    }
    if(first+n==games || (first+n)%8192==0)
      std::cout<<first+n<<" games, "<<wins<<" wins, "<<examples/2<<" pairs, "
               <<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<"s"<<std::endl;
  }
  idx.close();ids.close();
  return idx&&ids?0:5;
}
