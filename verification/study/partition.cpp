// Compare several eligibility rules with exact common prefixes.
// The environment is deterministic. A fork copies the entire player state,
// including local numbering. No action may condition on a judge result.
#define STUDY_CONTINUATION_ONLY
#include "gpu/after.cpp"
#include <bit>
namespace partition {
using namespace experiment;
using Mask=unsigned;
using Policy=lane::PolicyInput;
static constexpr int Count=10;
static constexpr const char* names[Count]={"reference","complete","six","before_three","from_three",
                                           "same","same_six","two","two_or_six","middle"};
struct Stats {
  int steps=0,win=0,at=-1,slot=-1,same=-1,from=-1,to=-1;
  uint64_t path=0;
};
using Rows=std::array<Stats,Count>;
struct Batch {
  int n=0;
  uint64_t identity=0;
  Rows rows;
};
struct Position {
  PlayerState player;
  Mask controllers;
  uint64_t path=0;
};
struct Pair:World {
  const Policy& next;
  Pair(const Policy& p,const Policy& q,Rng& r):World(p,r),next(q){}
  static Mask choices(int s,bool equal){
    bool open=s<3,six=s==6;
    bool which[Count]={false,true,six,open,!open,equal,six&&equal,s==2,s==2||six,s>=3&&s<6};
    Mask result=0;
    for(int j=0;j<Count;++j)if(which[j])result|=1u<<j;
    return result;
  }
  void step(Position& p,int u){
    if(p.player.s.gone[u]||real.b.visible(u,p.player.s.gone)!=1)throw std::logic_error("hidden choice");
    p.player.tap(u);p.path=p.path*0x9e3779b97f4a7c15ull+uint64_t(u+1);
  }
  Batch play(Mask subset){
    Batch batch{};
    batch.n=real.b.n;
    auto& rows=batch.rows;
    for(int j=0;j<real.b.n;++j){
      auto p=real.b.pos[j];
      for(int field:{int(p.x),int(p.y),int(p.z),int(real.type[j])})
        batch.identity=batch.identity*0x9e3779b97f4a7c15ull+uint64_t(field+123);
    }
    Position initial{};
    initial.player.s=fresh(real);initial.player.name.fill(-1);
    initial.controllers=subset;
    std::vector<Position> queue{initial};
    Public seen;
    while(!queue.empty()){
      Position current=std::move(queue.back());queue.pop_back();
      auto& a=current.player;
      while(a.used<real.b.n){
        observe(a,seen);
        std::vector<Candidate> old,other;
        auto& v=seen.v;
        int slot=int(v.bar.size());
        Mask chooseNew=choices(slot,true)&current.controllers;
        Mask chooseOld=~choices(slot,false)&current.controllers;
        if(chooseOld&&!policy.flow.rank(v,seen.kinds,policy,old)){
          if(slot!=6)throw std::logic_error("terminal");
          if(chooseNew&&next.flow.rank(v,seen.kinds,next,other))throw std::logic_error("new still live");
          break;
        }
        if(chooseNew&&!next.flow.rank(v,seen.kinds,next,other)){
          if(slot!=6||chooseOld)throw std::logic_error("mismatched terminal");
          break;
        }
        if(!chooseOld){step(current,seen.ids[other[0].tile]);continue;}
        if(!chooseNew){step(current,seen.ids[old[0].tile]);continue;}
        if(old.size()!=other.size())throw std::logic_error("availability mismatch");
        int b=old.front().tile,c=other.front().tile;
        if(b==c){step(current,seen.ids[b]);continue;}
        bool equal=v.type[b]==v.type[c];
        Mask advance=choices(slot,equal)&current.controllers;
        Mask keep=current.controllers&~advance;
        for(Mask m=current.controllers;m;m&=m-1){
          int j=std::countr_zero(m);
          Stats& r=rows[j];
          if(!(advance>>j&1))continue;
          if(r.at<0){
            r.at=a.used;r.slot=slot;r.same=equal;r.from=seen.ids[b];r.to=seen.ids[c];
          }
        }
        if(keep&&advance){
          Position split=current;
          split.controllers=advance;
          step(split,seen.ids[c]);
          queue.push_back(std::move(split));
          current.controllers=keep;
        }
        step(current,seen.ids[keep?b:c]);
      }
      if(a.used==real.b.n?!a.s.bar.empty():a.s.bar.size()!=6)throw std::logic_error("end");
      for(Mask m=current.controllers;m;m&=m-1){
        auto& r=rows[std::countr_zero(m)];
        r.steps=a.used;r.path=current.path;r.win=r.steps==real.b.n;
      }
    }
    return batch;
  }
};
} // namespace partition
int main(int argc,char**argv){
  using namespace partition;
  namespace fs=std::filesystem;
  if(argc!=9){std::cerr<<"dest cases seed jobs check_period actor heights mode\n";return 2;}
  fs::path dest=argv[1];
  int games=std::stoi(argv[2]),jobs=std::stoi(argv[4]),interval=std::stoi(argv[5]);
  auto seed=std::stoull(argv[3]);
  auto base=std::make_unique<partition::Policy>(),alt=std::make_unique<partition::Policy>();
  if(!base->model.load(argv[6])||!base->estimator.load(argv[7])||
     base->model.tactical||std::string(argv[8])!="stockroom")return 3;
  base->restore=1;base->flow.horizon=3;base->flow.kind=1;base->flow.bonus=30.;
  *alt=*base;alt->flow.horizon=0;alt->flow.pressure=0;alt->flow.capacityMode=1;
  if(games<=0||jobs<1||jobs>32||interval<=0||!fs::create_directories(dest))return 4;
  std::ofstream archive(dest/"plays.csv");
  archive<<"case,arm,n,identity,win,steps,path,first,slot,same,from,to,verified\n";
  int wins[Count]{},gain[Count]{},cost[Count]{},changed[Count]{};
  for(int offset=0;offset<games;offset+=32){
    int length=std::min(32,games-offset);
    std::vector<Batch> outcomes(length);
    share(jobs,length,[&](int index){
      int i=offset+index;
      Rng rng(i+seed);
      auto& b=outcomes[index];
      b=Pair(*base,*alt,rng).play((1u<<Count)-1);
      if(i%interval==0)for(int j=0;j<Count;++j){
        Rng replay(i+seed);
        auto r=Pair(*base,*alt,replay).play(1u<<j);
        if(b.identity!=r.identity||b.rows[j].path!=r.rows[j].path||
           b.rows[j].steps!=r.rows[j].steps||b.rows[j].win!=r.rows[j].win)
          throw std::logic_error("joint and separate runs differ");
      }
    });
    for(int j=0;j<length;++j){
      int i=offset+j;
      auto& b=outcomes[j];
      auto original=b.rows[0];
      for(int k=0;k<Count;++k){
        auto& a=b.rows[k];
        if(!a.steps||((a.path==original.path)!=(a.at<0)))throw std::logic_error("changed history");
        wins[k]+=a.win;gain[k]+=a.win>original.win;cost[k]+=a.win<original.win;changed[k]+=a.at>=0;
        archive<<i<<','<<names[k]<<','<<b.n<<','<<b.identity<<','<<a.win<<','<<a.steps<<','<<a.path
               <<','<<a.at<<','<<a.slot<<','<<a.same<<','<<a.from<<','<<a.to<<','<<(i%interval==0)<<'\n';
      }
    }
    if(offset==0||(offset+length)%512==0||offset+length==games){
      archive.flush();
      std::cout<<offset+length<<" cases, first "<<wins[0]<<" full "<<wins[1]<<" changes "<<changed[1]
               <<" gained "<<gain[1]<<" lost "<<cost[1]<<" six +"<<gain[2]<<" -"<<cost[2]<<std::endl;
    }
  }
  for(int j=0;j<Count;++j)
    std::cout<<names[j]<<" won "<<wins[j]<<" changed "<<changed[j]<<" +"<<gain[j]<<" -"<<cost[j]<<std::endl;
  archive.close();return archive?0:5;
}
