// Exercise CPU inference on *identical* training hypotheses. This is not
// the judge. The paired verifier uses the same initial shadow rule as Sim.
#include "screen.hpp"
#include "value.hpp"
#include "diverse.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace sheep;

struct Frame {
  int tile=-1,features[lane::WIDTH]{};
  float x[lane::Whole],logit;
  lane::Outcome pred;
};
static_assert(sizeof(Frame)==(1+192+lane::Whole+5)*4);
int main(int argc,char**argv){
  const bool relaxed=argc==7&&std::string(argv[6])=="--relaxed";
  if((argc!=6&&!relaxed)||std::filesystem::exists(argv[1]))return 1;
  int count=std::stoi(argv[2]);uint64_t seed=std::stoull(argv[3]);
  lane::Player model;
  lane::Forecast critic;
  if(!model.load(argv[4])||!critic.load(argv[5]))return 2;
  std::ofstream out(argv[1],std::ios::binary);
  int total=0;
  std::vector<Frame> frames(286);
  for(int i=0;i<count;++i){
    Rng r(seed+i);
    Level l=practice::diversified(r);
    auto state=fresh(l);
    Sim sim(l.b,Policy::tuned());
    sim.load(state,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=l.types;
    for(int t=0;t<l.b.n;++t)if(sim.d.blk[t])sim.peek(t);
    frames.assign(286,Frame{});
    int n=0;
    while(!sim.done()){
      auto& rec=frames[n];
      int act=lane::greedy(model,sim,&rec.logit,relaxed);
      if(act<0)break;
      rec.tile=act;
      lane::Input input;
      if(!input.prepare(sim,model.plus)||!input.features(sim,act,rec.x,relaxed)||
         !critic.inventory(sim,rec.features))return 3;
      rec.pred=critic.evaluate(rec.features);
      if(!sim.dryStep(act))return 4;
      ++n;
    }
    total+=n;
    out.write(reinterpret_cast<char*>(frames.data()),frames.size()*sizeof(Frame));
  }
  out.close();
  std::cout<<count<<" games, "<<total<<" active frames\n";
  return out?0:5;
}
