// Sample decisions uniformly along a synthetic blind trajectory, including
// high-slack positions. Commit contenders and their ranks before any rollout.
// The outcomes file deliberately contains no model inputs.
#define STUDY_CONTINUATION_ONLY
#include "after.cpp"
#include <iomanip>

namespace switches {
using namespace experiment;
namespace fs=std::filesystem;
constexpr int WIDTH=5;
struct Move {
  int rank=-1, publicIndex=-1, judge=-1;
  int steps=-1, hits=-1, join=-1;
};
struct Site {
  int game, after, options, count, tray, faces, symbol, got;
  std::array<Move,WIDTH> moves{};
};
static_assert(sizeof(Move)==24&&sizeof(Site)==152);
struct Trace {
  int n=0,steps=0,win=0,flipped=0,mixed=0,tests=0,merged=0;
  std::uint64_t path=0;
  std::vector<Site> pending;
};

struct Experiment:World {
  using World::World;
  std::vector<PlayerState> record;
  static bool same(const PlayerState& a,const PlayerState& b){
    // The only operations here are observe() and tap(). Test every field
    // they can change. A difference in symbol renaming counts as a miss.
    return a.used==b.used&&a.hits==b.hits&&a.distinct==b.distinct&&
           a.s.last==b.s.last&&a.s.bar==b.s.bar&&a.s.gone==b.s.gone&&
           a.name==b.name&&a.s.type==b.s.type;
  }
  void contender(Site& question,Move& move,bool memo){
    auto s=record[question.after];
    int tile=move.judge;
    Public v;
    while(tile>=0){
      if(s.s.gone[tile]||real.b.visible(tile,s.s.gone)!=1)throw std::logic_error("blocked");
      s.tap(tile);
      if(s.used==real.b.n)break;
      observe(s,v);
      if(memo&&s.used<int(record.size())&&same(s,record[s.used])){
        move.join=s.used;
        s=record.back();
        break;
      }
      int j=choose(v);
      tile=j<0?-1:v.ids[j];
    }
    if((s.used==real.b.n&&!s.s.bar.empty())||(s.used<real.b.n&&s.s.bar.size()!=6))
      throw std::logic_error("inconsistent terminal position");
    move.steps=s.used;move.hits=s.hits;
  }

  void follow(int game,Trace& out,Rng& rng,int period,int level){
    out.n=real.b.n;
    PlayerState s;
    s.s=fresh(real);s.name.fill(-1);
    Public v;
    record.reserve(out.n+1);
    // A random offset per block gives equal inclusion probability at every
    // clock tick, without selecting roots according to their future fate.
    int sample=rng.below(period);
    for(;;){
      observe(s,v);
      record.push_back(s);
      if(s.used==out.n)break;
      std::vector<Candidate> rank;
      if(!policy.flow.rank(v.v,v.kinds,policy,rank)){
        if(s.s.bar.size()!=CAP-1)throw std::logic_error("early end");
        break;
      }
      if(sample==s.used){
        sample=(sample/period+1)*period+rng.below(period);
        if(rank.size()>1){
          const int n=int(rank.size()),width=std::min(n,WIDTH);
          auto& question=out.pending.emplace_back(Site{game,s.used,n,width,int(s.s.bar.size()),
                                           int(v.ids.size()),v.v.type[rank.front().tile],s.hits});
          for(int j=0;j<width;j++){
            // Original top four plus one lower-ranked exploration if present.
            int pos=j==WIDTH-1?j+rng.below(n-j):j;
            int option=rank[pos].tile,physical=v.ids[option];
            if(!v.v.lit[option]||s.s.type[physical]!=v.v.type[option])throw std::logic_error("alignment");
            question.moves[j]=Move{pos,option,physical};
          }
        }
      }
      int i=v.ids[rank.front().tile];
      if(real.b.visible(i,s.s.gone)!=1)throw std::logic_error("hidden baseline");
      out.path=out.path*0x9e3779b97f4a7c15ull+std::uint64_t(i+1);
      behavior.push_back(i);s.tap(i);
    }
    out.steps=s.used;out.win=out.steps==out.n;
    if(out.win&&!s.s.bar.empty())throw std::logic_error("win");
    // The original tap, clock, public label numbering and the order of
    // alternatives are fixed now. Only this phase may assign outcomes.
    for(auto& question:out.pending){
      auto& ref=question.moves.front();
      ref.steps=out.steps;ref.hits=s.hits;
      if(ref.judge!=behavior.at(question.after))throw std::logic_error("rank");
      bool changed=false;
      for(int j=0;j<question.count;++j){
        auto& move=question.moves[j];
        if(j){
          contender(question,move,level!=0);
          ++out.tests;out.merged+=move.join>0;
          changed|=(move.steps==out.n)!=out.win;
        }
        if(level==2){
          Move test=move;test.join=-1;
          contender(question,test,false);
          if(test.steps!=move.steps||test.hits!=move.hits)throw std::logic_error("replay check failed");
        }
      }
      out.mixed+=changed;out.flipped|=changed;
    }
  }
};
} // namespace switches

#ifndef STUDY_SWEEP_ONLY
int main(int argc,char** argv){
  using namespace switches;
  if(argc!=7){std::cerr<<"destination games seed jobs period memo[0/1/2]\n";return 1;}
  fs::path dst=argv[1];
  int n=std::stoi(argv[2]),jobs=std::stoi(argv[4]),period=std::stoi(argv[5]),memo=std::stoi(argv[6]);
  uint64_t base=std::stoull(argv[3]);
  auto p=std::make_unique<lane::PolicyInput>();p->load();
  auto& flow=p->flow;
  if(flow.horizon!=3||flow.pressure!=3||flow.kind!=1||flow.effort!=256||flow.bonus!=30||
     flow.lens||flow.pair||flow.risk||flow.advice.reader||flow.chain||flow.messages||flow.pace||flow.veto||
     flow.alternative.model||flow.capacityMode||p->model.capacity)
    throw std::runtime_error("expected the frozen three-triple teacher");
  if(n<=0||jobs<1||jobs>32||period<1||memo<0||memo>2||!fs::create_directories(dst))return 3;
  std::ofstream stamp(dst/"params.json"),data(dst/"sites",std::ios::binary),table(dst/"cases.csv");
  stamp<<"{\"games\":"<<n<<",\"seed\":"<<base<<",\"period\":"<<period<<",\"width\":"<<WIDTH
       <<",\"check\":"<<memo<<",\"jobs\":"<<jobs<<"}\n";
  stamp.close();
  table<<"case,n,win,steps,path,sites,alternatives,merged,mixed,changed\n";
  int64_t wins=0,count=0,tests=0,mixed=0,merged=0,up=0,down=0;
  for(int i=0;i<n;i+=32){
    int m=std::min(32,n-i);
    std::vector<Trace> provisional(m);
    share(jobs,m,[&](int j){
      auto id=i+j;
      Rng layout(base+id),draw((base+id)^0x7ac44e5b26ac44d7ull);
      Experiment play(*p,layout);
      play.follow(id,provisional[j],draw,period,memo);
    });
    for(int j=0;j<m;++j){
      auto& r=provisional[j];int samples=int(r.pending.size());
      if(samples)data.write(reinterpret_cast<const char*>(r.pending.data()),samples*sizeof(switches::Site));
      table<<i+j<<','<<r.n<<','<<r.win<<','<<r.steps<<','<<r.path<<','<<samples<<','<<r.tests<<','
           <<r.merged<<','<<r.mixed<<','<<r.flipped<<'\n';
      wins+=r.win;count+=samples;tests+=r.tests;mixed+=r.mixed;merged+=r.merged;
      up+=!r.win&&r.flipped;down+=r.win&&r.flipped;
    }
    if(i==0||(i+m)%256==0||i+m==n){
      data.flush();table.flush();
      if(!data||!table)throw std::runtime_error("failed write");
      std::cout<<i+m<<" games "<<wins<<" won "<<count<<" sites "<<tests<<" alternatives "<<merged
               <<" exact merges "<<mixed<<" mixed sites "<<up<<" potential saves "<<down<<" at risk"<<std::endl;
    }
  }
  table.close();data.close();return stamp&&table&&data?0:5;
}
#endif
