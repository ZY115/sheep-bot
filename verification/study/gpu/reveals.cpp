// Generate matched synthetic labels for the conditional face model. The data
// loader can only see the recorded mask. Seed ranges do not include any test.
#include "screen.hpp"
#include "diverse.hpp"
#include "player.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
using namespace sheep;

namespace {
struct Deck {
  int n,k;
  uint32_t p[288];
};
struct Sample {
  uint32_t deck,query,bits[9];
};
static_assert(sizeof(Deck)==290*4&&sizeof(Sample)==11*4);
bool make(int index,uint64_t seed,Deck& data,std::vector<Sample>& samples,
          const lane::Player* model,int spacing){
  Rng r(seed+index);
  Level l=practice::diversified(r);
  if(l.b.n>288||l.types>20)return false;
  data.n=l.b.n;data.k=l.types;
  for(int i=0;i<data.n;i++){
    const auto& p=l.b.pos[i];
    if(p.x<0||p.x>127||p.y<0||p.y>127||l.b.height[i]>255)return false;
    data.p[i]=p.x+(p.y<<7)+(l.b.height[i]<<14)+(l.type[i]<<22);
  }
  Policy p=Policy::tuned();
  Sim s(l.b,p);s.load(fresh(l),std::vector<int8_t>(l.type.begin(),l.type.end()));
  s.kinds=l.types;
  for(int j=0;j<l.b.n;j++)if(s.d.blk[j])s.peek(j);
  int act=-1;
  const int start=r.below(spacing);
  const bool neural=model&&index%4==0;
  for(int step=0;!s.done();step++){
    if(neural){act=lane::greedy(*model,s);if(act<0)break;}
    else if(!s.best(act))break;
    const auto& d=s.d;
    if(step%spacing==start){
      Sample q{};q.deck=index;
      int pick=-1,count=0;
      const int radius=r.below(4)?1:2;
      for(int i=0;i<data.n;i++){
        if(!d.blk[i]||d.vis[i])q.bits[i/32]|=1u<<(i%32);
        else if(!d.shut[i]&&d.blk[i]<=radius&&!r.below(++count))pick=i;
      }
      if(pick>=0){
        q.query=pick;
        if(q.bits[pick/32]>>(pick%32)&1)return false;
        samples.push_back(q);
      }
    }
    if(!s.dryStep(act))return false;
  }
  return true;
}
}
int main(int argc,char**argv){
  if(argc!=6&&argc!=7)return 2;
  std::string name=argv[1];
  int n=std::stoi(argv[2]),jobs=std::stoi(argv[4]),space=std::stoi(argv[5]);
  uint64_t seed=std::stoull(argv[3]);
  if(n<=0||space<1||jobs<1||jobs>32||
     std::filesystem::exists(name+".maps")||std::filesystem::exists(name+".obs"))return 3;
  lane::Player net{};
  if(argc==7&&!net.load(argv[6]))return 4;
  std::ofstream maps(name+".maps",std::ios::binary),obs(name+".obs",std::ios::binary);
  uint64_t records=0;
  for(int j=0;j<n;j+=1024){
    int m=std::min(1024,n-j);
    std::vector<Deck> decks(m);
    std::vector<std::vector<Sample>> cases(m);
    share(jobs,m,[&](int i){
      if(!make(j+i,seed,decks[i],cases[i],argc==7?&net:nullptr,space))std::abort();
    });
    for(auto& row:cases){
      obs.write(reinterpret_cast<char*>(row.data()),row.size()*sizeof(Sample));
      records+=row.size();
    }
    maps.write(reinterpret_cast<char*>(decks.data()),decks.size()*sizeof(Deck));
    if((j+m)%16384==0||j+m==n)std::cout<<j+m<<" decks "<<records<<" observations\n"<<std::flush;
    if(!maps||!obs)return 5;
  }
  obs.close();maps.close();
  return maps&&obs?0:6;
}
