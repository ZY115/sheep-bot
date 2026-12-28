// Collect matched action sets from independent synthetic games, with no
// access to outcome or hidden contents until the trajectory is frozen.
#define STUDY_CONTINUATION_ONLY
#include "after.cpp"
#include "../horizon.hpp"
#include "exposure.hpp"
namespace crisis {
using namespace experiment;
namespace fs=std::filesystem;
using Encoder=lane::Exposure;
constexpr int Width=6;
struct Record {
  int game,after,n,open,shown,choices,tray,hits,ready,instant,risky;
  int labels[Width][4]{}; // lower, upper, demonstrated by reordering, blind outcome (-1 if not run)
};
struct Sample {
  Record info;
  int tile[Width]{};
  _Float16 x[Width][Encoder::Dim]{};
};
static_assert(sizeof(Record)==35*4);
struct Game {
  int n=0,steps=0,hits=0,skipped=0,risky=0,easy=0,win=0;
  int diff=0,gain=0,loss=0,escapes=0;
  int64_t nodes=0;
  uint64_t hash=0;
  std::vector<Sample> samples;
};
struct Collector:World {
  using World::World;
  std::vector<PlayerState> original;
  void keep(int id,const PlayerState& s,const Public& x,const std::vector<Candidate>& choices,
            Game& game,Rng& rng,int frequent,int sparse){
    auto& v=x.v;
    if(choices.size()<2||s.s.bar.size()<2||s.s.bar.size()>5||v.pos.size()>64)return;
    int held[MAXT]{},bright[MAXT]{};
    for(int t:v.bar)++held[t];
    for(int i=0;i<int(v.pos.size());++i)if(v.lit[i])++bright[v.type[i]];
    int ready=0,hits=0;
    for(int t=0;t<x.kinds;++t){
      ready+=held[t]+bright[t]>=3;hits+=held[t]==2&&bright[t]>0;
    }
    bool risk=v.bar.size()>=3&&(!ready||(!hits&&v.bar.size()>=4&&ready<2));
    if(risk)++game.risky;else ++game.easy;
    int rate=risk?frequent:sparse;
    if(!rate||rng.below(rate))return;
    lane::Skyline g;
    int width=std::min(int(choices.size()),Width);
    if(!g.read(v,x.kinds)||g.q.group!=ready||g.q.hit!=hits||Encoder::urgent(g.q)!=risk)
      throw std::logic_error("public trigger");
    std::vector<int> legal;
    auto image=v;
    for(int i=0;i<g.n;++i){
      if(v.lit[i])legal.push_back(i);
      image.pos[i].z=-g.depth[i];
    }
    for(int i=g.n;i<g.m;++i)image.past[i-g.n].z=-g.depth[i];
    std::vector<lane::Moments> features;
    if(!g.extract(image,legal,features))throw std::logic_error("geometry");
    if(policy.restore)policy.estimator.correct(features,policy.restore,policy.gain);
    Encoder::Rows data;
    if(!Encoder::encode(v,g,legal,features,choices,width,data)){++game.skipped;return;}
    auto& item=game.samples.emplace_back();
    item.info={id,s.used,game.n,int(legal.size()),g.n,width,g.q.slot,s.hits,ready,hits,int(risk)};
    for(int i=0;i<width;++i){
      int t=choices[i].tile;
      if(!v.lit[t])throw std::logic_error("blocked");
      item.tile[i]=x.ids.at(t);
      for(int j=0;j<Encoder::Dim;++j){
        float a=data[i][j];
        if(!(std::abs(a)<32000))throw std::logic_error("invalid feature");
        item.x[i][j]=_Float16(a);
      }
    }
  }

  void commit(int id,Rng& random,Game& game,int frequent,int sparse,bool retry){
    game.n=real.b.n;
    PlayerState s;
    s.s=fresh(real);s.name.fill(-1);
    if(retry)original.reserve(game.n);
    game.samples.reserve(24);
    Public v;
    while(s.used<game.n){
      observe(s,v);
      std::vector<Candidate> rank;
      if(!policy.flow.rank(v.v,v.kinds,policy,rank)){
        if(s.s.bar.size()!=CAP-1)throw std::logic_error("stop");
        break;
      }
      if(retry)original.push_back(s);
      keep(id,s,v,rank,game,random,frequent,sparse);
      int i=v.ids.at(rank[0].tile);
      if(real.b.visible(i,s.s.gone)!=1)throw std::logic_error("hidden move");
      game.hash=game.hash*0x9e3779b97f4a7c15ull+std::uint64_t(i+1);
      behavior.push_back(i);s.tap(i);
    }
    game.win=s.used==game.n;game.steps=s.used;game.hits=s.hits;
    if(game.win&&!s.s.bar.empty())throw std::logic_error("tray");
  }
  // Replay the recorded continuation with this one card brought forward,
  // skipping its old occurrence. A legal prefix gives a lower bound only.
  int witness(const Check& q,certificate::State s,int first,int offset,int attained){
    const int initial=(s.tray+s.n)/3;
    s=q.step(s,first);
    for(int j=offset;j<int(behavior.size());++j){
      int h=q.order[behavior[j]];
      if(h==first)return attained;
      if(!q.safe(s,h))break;
      s.take(h,q.kind[h]);
    }
    return initial-(s.tray+s.n)/3;
  }
  int continuation(int clock,int first){
    PlayerState s=original.at(clock);
    Public v;
    for(int i=first;i>=0;){
      if(real.b.visible(i,s.s.gone)!=1)throw std::logic_error("hidden continuation");
      s.tap(i);
      if(s.used==real.b.n)break;
      observe(s,v);
      int k=choose(v);i=k<0?-1:v.ids[k];
    }
    return s.hits;
  }
  void label(Game& game,int budget,int retry){
    auto oracle=judge();
    auto& q=*oracle;
    certificate::Horizon solver(q,7);
    auto s=q.start;
    int clock=0;
    for(auto& sample:game.samples){
      auto& site=sample.info;
      while(clock<site.after)s=q.step(s,q.order[behavior.at(clock++)]);
      if(site.tray!=s.tray||behavior.at(clock)!=sample.tile[0])throw std::logic_error("record");
      int remaining=game.n/3-site.hits;
      for(int k=0;k<site.choices;++k){
        int move=sample.tile[k],i=q.order[move];
        int seen=witness(q,s,i,clock,game.hits-site.hits);
        int blind=k==0?game.hits-site.hits:-1;
        if(k>0&&retry>k)blind=continuation(clock,move)-site.hits;
        auto result=solver.first(s,i,remaining,budget,std::max(seen,blind));
        auto& y=site.labels[k];
        y[0]=result.lo;y[1]=result.hi;y[2]=seen;y[3]=blind;
        if(y[1]>remaining||seen>y[0]||blind>y[0]||y[0]<0)throw std::logic_error("labels");
      }
      bool more=false,less=false,save=false;
      auto& base=site.labels[0];
      for(int k=1;k<site.choices;++k){
        auto& a=site.labels[k];
        more|=a[0]>base[1];less|=a[1]<base[0];
        save|=a[0]==remaining&&base[1]<remaining;
      }
      game.diff+=more||less;game.gain+=more;game.loss+=less;game.escapes+=save;
    }
    game.nodes=solver.expanded;
  }
};
} // namespace crisis

int main(int argc,char** argv){
  using namespace crisis;
  if(argc!=9){std::cerr<<"folder games seed jobs budget frequent sparse retries\n";return 2;}
  fs::path dest=argv[1];
  uint64_t seed=std::stoull(argv[3]);
  int n=std::stoi(argv[2]),jobs=std::stoi(argv[4]),budget=std::stoi(argv[5]);
  int frequent=std::stoi(argv[6]),sparse=std::stoi(argv[7]),retry=std::stoi(argv[8]);
  auto policy=std::make_unique<lane::PolicyInput>();policy->load();
  if(n<=0||jobs<=0||jobs>32||budget<1||sparse<0||frequent<0||retry<0||retry>Width||
     policy->flow.review.rule||policy->flow.chain||!fs::create_directories(dest))return 3;
  std::ofstream files(dest/"rows",std::ios::binary),features(dest/"columns",std::ios::binary);
  std::ofstream list(dest/"games.csv"),args(dest/"params.json");
  args<<"{\"games\":"<<n<<",\"seed\":"<<seed<<",\"jobs\":"<<jobs<<",\"budget\":"<<budget
      <<",\"frequent\":"<<frequent<<",\"sparse\":"<<sparse<<",\"retries\":"<<retry<<"}\n";
  args.close();
  list<<"case,n,steps,win,risky,easy,kept,skipped,mixed,better,worse,saved,nodes,path\n";
  int sites=0,wins=0,any=0,gain=0,loss=0,save=0,urgent=0,common=0;
  int64_t work=0;
  for(int start=0;start<n;start+=32){
    int m=std::min(32,n-start);
    std::vector<Game> batch(m);
    share(jobs,m,[&](int j){
      int id=start+j;
      Rng layout(seed+id),random((seed+id)^0x159a30c289b7cc03ull);
      Collector c(*policy,layout);
      c.commit(id,random,batch[j],frequent,sparse,retry>1);
      c.label(batch[j],budget,retry);
    });
    for(int j=0;j<m;++j){
      const auto& g=batch[j];int count=int(g.samples.size());
      list<<start+j<<','<<g.n<<','<<g.steps<<','<<g.win<<','<<g.risky<<','<<g.easy<<','<<count<<','
          <<g.skipped<<','<<g.diff<<','<<g.gain<<','<<g.loss<<','<<g.escapes<<','<<g.nodes<<','<<g.hash<<'\n';
      for(auto& item:g.samples){
        files.write(reinterpret_cast<const char*>(&item.info),sizeof(Record));
        features.write(reinterpret_cast<const char*>(item.x),sizeof(item.x));
      }
      wins+=g.win;sites+=count;any+=g.diff;gain+=g.gain;loss+=g.loss;save+=g.escapes;
      urgent+=g.risky;common+=g.easy;work+=g.nodes;
    }
    if(!start||(start+m)%256==0||start+m==n){
      files.flush();features.flush();list.flush();
      if(!files||!features||!list)throw std::logic_error("output");
      std::cout<<start+m<<" games wins "<<wins<<" urgent "<<urgent<<" rest "<<common<<" sampled "<<sites
               <<" diff "<<any<<" up "<<gain<<" down "<<loss<<" viable "<<save<<" work "<<work<<std::endl;
    }
  }
  files.close();features.close();list.close();
  return files&&features&&list?0:4;
}
