// Synthetic training data only. Precompute direct-cover visibility for up to
// six overlapping parents. Neither the generator nor the deck IDs are exposed
// to the actor. Exported game states are for training and CPU/GPU equivalence.
#define main data_entry
#include "../duels.cpp"
#undef main
#include <array>
#include <bit>
#include "diverse.hpp"
#include "features.h"
#include "surface.h"
constexpr int Size=288,NeighborsCount=6;
struct Tile {
  int32_t kind,h,load,nabove,nbelow;
  int32_t above[NeighborsCount],below[NeighborsCount];
  uint32_t lo,hi;
};
struct Game {
  int32_t n,k;
  Tile cells[Size];
};
static_assert(sizeof(Tile)==19*4);
static_assert(sizeof(Game)==(2+Size*19)*4);

bool exportBoard(Game& out,const Level& l,bool surface=false){
  const Board& b=l.b;
  if(b.n>Size || l.types>18)return false;
  out={};out.n=b.n;out.k=l.types;
  int depth[Size]={};
  auto distance=[&](auto&& recur,int i)->int{
    if(depth[i])return depth[i];
    int result=1;
    for(int p:b.above[i])result=std::max(result,1+recur(recur,p));
    return depth[i]=result;
  };
  for(int i=0;i<b.n;++i){
    auto& c=out.cells[i];c.h=b.height[i];c.load=b.load[i];c.kind=l.type[i];
    if(surface){
      int pile=0;
      for(int j=i;j>=0;){
        int next=-1;
        for(int w:b.under[j])if(std::abs(b.pos[w].x-b.pos[j].x)+std::abs(b.pos[w].y-b.pos[j].y)==1)next=w;
        pile+=next>=0;j=next;
      }
      lane::Surface s{b.pos[i].x,b.pos[i].y,distance(distance,i),pile};
      if(s.x<0||s.y<0||s.x>127||s.y>127||s.depth>255||s.pile>511)return false;
      c.h=s.estimate();c.load=s.pack();
    }
    if(b.under[i].size()>NeighborsCount || b.over[i].size()>NeighborsCount)return false;
    c.nabove=int(b.over[i].size());c.nbelow=int(b.under[i].size());
    for(int j=0;j<c.nabove;++j)c.above[j]=b.over[i][j].id;
    for(int j=0;j<c.nbelow;++j)c.below[j]=b.under[i][j];
    uint64_t lut=0;
    for(int mask=0;mask<(1<<c.nabove);mask++){
      uint64_t covered=0;
      for(int j=0;j<c.nabove;++j)if(mask>>j&1)covered|=b.over[i][j].mask;
      if(std::popcount(covered)<=38)lut|=uint64_t(1)<<mask;
    }
    c.lo=uint32_t(lut);c.hi=uint32_t(lut>>32);
  }
  return true;
}
// Curriculum for a specialist facing weak spatial correlations. Use a
// range of symbol counts so that low-success boards have easier neighbours.
// Neither the sampler identity nor the type count is supplied to the agent.
Level scattered(Rng& r,bool uniform){
  const int k=uniform||r.below(3)==0?15:11+r.below(6);
  const int shape=r.below(16);
  Level l=makeShape(r,k,shape<11?daily:shape<14?modern:classic);
  const int group=uniform?0:r.below(16);
  if(group<8)dealEven(l,r);
  else if(group<11)dealOther(l,r,"noise",.25+.67*r.real());
  else if(group<14)dealOther(l,r,"all",16.+57*r.real());
  else if(group==14)dealOther(l,r,"seg",50.+112*r.real());
  else dealMixed(l,r);
  return l;
}

int main(int argc,char**argv){
  const bool uniform=argc==6&&std::string(argv[5])=="uniform";
  const bool stress=uniform||(argc==6&&std::string(argv[5])=="scattered");
  const bool surface=stress||(argc==6 && std::string(argv[5])=="surface");
  const bool rich=surface || (argc==6 && std::string(argv[5])=="rich");
  if((argc!=5&&!rich)||std::filesystem::exists(argv[1]))return 2;
  int count=std::stoi(argv[2]),workers=std::stoi(argv[4]);
  uint64_t seed=std::stoull(argv[3]);
  if(count<1 || workers<1 || workers>32)return 2;
  std::ofstream out(argv[1],std::ios::binary);
  std::atomic<int> retries{0};
  for(int k=0;k<count;k+=512){
    int n=std::min(512,count-k);
    std::vector<Game> games(n);
    share(workers,n,[&](int i){
      Rng r(seed+k+i);
      while(!exportBoard(games[i],stress?scattered(r,uniform):
                         rich?practice::diversified(r):trainingBoard(r),surface))++retries;
    });
    out.write(reinterpret_cast<const char*>(games.data()),games.size()*sizeof(Game));
    if(!out)return 4;
    if((k+n)%16384==0)std::cout<<k+n<<" boards, "<<retries<<" rejected shapes"<<std::endl;
  }
  out.close();return out?0:3;
}
