// Same seed block as GPU validation. Uses the existing C++ simulator to check
// transfer. Neither greedy policy is given external training hints.
#define ACTOR_FUNCTIONS_ONLY
#include "../actors.cpp"
#include "player.hpp"
int main(int argc,char**argv) {
  if(argc<7)return 2;
  const int count=std::stoi(argv[2]),jobs=std::stoi(argv[4]);
  const auto seed=std::stoull(argv[3]);
  if(std::filesystem::exists(argv[1]))return 3;
  auto old=std::make_unique<Net>();if(!old->load(argv[5]))return 4;
  std::vector<lane::Player> players(argc-6);
  for(int k=6;k<argc;++k)if(!players[k-6].load(argv[k]))return 5;
  std::vector<std::vector<int>> result(count);
  share(jobs,count,[&](int i){
    Rng r(seed+i);
    auto l=trainingBoard(r);
    auto& line=result[i];
    line={l.b.n,l.types,greedy(l,*old,0),greedy(l,*old,3)};
    State state=fresh(l);look(l,state);
    for(auto& m:players){
      Sim sim(l.b,Policy::tuned());
      sim.load(state,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=l.types;
      while(!sim.done()){
        int a=lane::greedy(m,sim);
        if(a<0)break;
        if(!sim.dryStep(a))std::abort();
      }
      line.push_back(sim.d.left);
    }
  });
  std::ofstream out(argv[1]);
  out<<"id,n,types,old,mix";
  for(int i=6;i<argc;++i)out<<",net"<<i-6;
  out<<"\n";
  for(int i=0;i<count;++i){out<<i;for(int k:result[i])out<<","<<k;out<<"\n";}
  out.close();
  for(size_t k=2;k<result[0].size();++k){
    int wins=0,plus=0,minus=0,left=0;
    for(auto& r:result)wins+=!r[k],plus+=!r[k]&&r[2],minus+=r[k]&&!r[2],left+=r[k];
    std::cout<<k-2<<" "<<wins<<"/"<<count<<" +"<<plus<<" -"<<minus<<" avg left "<<double(left)/count<<"\n";
  }
  return out?0:6;
}
