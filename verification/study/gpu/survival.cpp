// Reuse frozen paired episodes. Recompute every public tap before creating
// a full-information label. Output format: uint8[sites][5][4][2].
// The axes are contender, capacity (4,5,6,7), lower/upper clear count.
#define STUDY_SWEEP_ONLY
#include "duals.cpp"
#include "../horizon.hpp"
#include <sstream>
namespace switches {
using Band=std::array<uint8_t,2>;
using Packet=std::array<std::array<Band,4>,WIDTH>;
static_assert(sizeof(Packet)==40);
struct Episode {
  int id,n,win,steps,count;
  uint64_t hash;
  std::vector<Site> sites;
  std::vector<Packet> answers;
  int64_t nodes=0,tests=0,unresolved=0;
  void read(std::ifstream& table,std::ifstream& rows,int expected){
    std::string line;
    if(!std::getline(table,line))throw std::runtime_error("cases missing");
    std::replace(line.begin(),line.end(),',',' ');
    std::istringstream f(line);
    f>>id>>n>>win>>steps>>hash>>count;
    if(!f||id!=expected||count<0||count>steps||int(n==steps)!=win||n>certificate::N)
      throw std::runtime_error("invalid game header");
    sites.resize(count);answers.resize(count);
    if(count&&!rows.read(reinterpret_cast<char*>(sites.data()),sizeof(Site)*count))
      throw std::runtime_error("missing actions");
  }
};
struct Rerun:World {
  using World::World;
  void recover(const Episode& e){
    if(e.n!=real.b.n)throw std::logic_error("layout size");
    PlayerState s;
    s.s=fresh(real);s.name.fill(-1);
    Public v;
    uint64_t path=0;int count=0;
    while(s.used<e.n){
      observe(s,v);
      std::vector<Candidate> rank;
      if(!policy.flow.rank(v.v,v.kinds,policy,rank)){
        if(s.s.bar.size()!=CAP-1)throw std::logic_error("early stop");
        break;
      }
      if(count<e.count&&e.sites[count].after==s.used){
        const auto& b=e.sites[count++];
        if(b.game!=e.id||b.options!=int(rank.size())||b.tray!=int(s.s.bar.size())||
           b.got!=s.hits||b.faces!=int(v.ids.size())||b.count!=std::min(WIDTH,b.options)||
           b.symbol!=v.v.type[rank.front().tile]||b.moves[0].steps!=e.steps)
          throw std::logic_error("changed decision");
        for(int j=0;j<b.count;++j){
          const auto& x=b.moves[j];
          if(x.rank<j||x.rank>=b.options||(j<WIDTH-1&&x.rank!=j)||x.publicIndex!=rank[x.rank].tile||
             x.judge!=v.ids.at(x.publicIndex)||x.steps<=s.used||x.steps>e.n||
             x.steps!=3*x.hits+(x.steps==e.n?0:6))throw std::logic_error("changed alternative");
        }
      }
      int i=v.ids.at(rank.front().tile);
      behavior.push_back(i);s.tap(i);
      path=path*0x9e3779b97f4a7c15ull+uint64_t(i+1);
    }
    if(s.used!=e.steps||path!=e.hash||count!=e.count)throw std::logic_error("changed path");
  }
  void evaluate(Episode& e,int len,int allowance){
    recover(e);
    auto oracle=judge();
    auto& q=*oracle;
    for(int cap=4;cap<=7;++cap){
      certificate::Horizon h(q,cap);
      auto s=q.start;
      int clock=0;
      for(int l=0;l<e.count;++l){
        auto& site=e.sites[l];
        while(clock<site.after)s=q.step(s,q.order[behavior.at(clock++)]);
        if(s.tray!=site.tray||3*site.got!=clock-s.tray)
          throw std::logic_error("unmatched tray");
        int remaining=e.n/3-site.got;
        for(int k=0;k<site.count;++k){
          auto& a=site.moves[k];
          int witness=cap==7?a.hits-site.got:0;
          auto y=h.first(s,q.order[a.judge],cap==7?remaining:len,allowance,witness);
          y.valid();
          if(y.lo<witness||y.hi>remaining)throw std::logic_error("bad label");
          e.answers[l][k][cap-4]=Band{uint8_t(y.lo),uint8_t(y.hi)};
          e.unresolved+=y.lo<y.hi&&y.lo<(cap==7?remaining:len);
          ++e.tests;
        }
      }
      e.nodes+=h.expanded;
    }
  }
};
} // namespace switches

int main(int argc,char** argv){
  using namespace switches;
  if(argc!=9){std::cerr<<"folder out seed start games jobs horizon nodes\n";return 1;}
  fs::path root=argv[1],dest=argv[2];
  uint64_t seed=std::stoull(argv[3]);
  int start=std::stoi(argv[4]),n=std::stoi(argv[5]),jobs=std::stoi(argv[6]);
  int len=std::stoi(argv[7]),allowance=std::stoi(argv[8]);
  if(start<0||n<1||jobs<=0||jobs>32||len<1||allowance<1||fs::exists(dest))return 2;
  auto p=std::make_unique<lane::PolicyInput>();p->load();
  std::ifstream table(root/"cases.csv"),rows(root/"sites",std::ios::binary);
  std::string header;std::getline(table,header);
  int offset=0,total=0;
  for(int i=0;i<start;++i){Episode e;e.read(table,rows,i);offset+=e.count;}
  std::ofstream out(dest,std::ios::binary);
  int64_t tests=0,nodes=0,unknown=0;
  for(int first=start;first<start+n;first+=64){
    int block=std::min(64,start+n-first);
    std::vector<Episode> cases(block);
    for(int j=0;j<block;++j)cases[j].read(table,rows,first+j);
    share(jobs,block,[&](int j){
      Rng r(seed+first+j);
      Rerun x(*p,r);
      x.evaluate(cases[j],len,allowance);
    });
    for(auto& e:cases){
      total+=e.count;tests+=e.tests;nodes+=e.nodes;unknown+=e.unresolved;
      if(e.count)out.write(reinterpret_cast<const char*>(e.answers.data()),sizeof(Packet)*e.count);
    }
    if(first==start||(first+block-start)%512==0||first+block==start+n){
      out.flush();
      if(!out)throw std::logic_error("output write failed");
      std::cout<<first+block-start<<" from "<<start<<" offset "<<offset<<" sites "<<total
        <<" queries "<<tests<<" expanded "<<nodes<<" unresolved "<<unknown<<std::endl;
    }
  }
  out.close();
  return out?0:3;
}
