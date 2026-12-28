// All scoring is on blinding-preserving public trajectories. Never replay
// another policy's observations as a complete-game result.
#include "screen.hpp"
#include "frontier.hpp"
#include "gpu/observed.hpp"
#include "gpu/anticipate.hpp"
#include "gpu/symbol_net.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
namespace survey {
using namespace sheep;
using namespace anticipate;
namespace fs=std::filesystem;
enum { Learned=Count,Direct,Combined,Limit };
static std::unique_ptr<SymbolNet> reader;
static int models(){return reader?int(Limit):int(Count);}
static const char* identify(int k){
  return k==Learned?"learned":k==Direct?"direct":k==Combined?"combined":names[k];
}
struct Full:Forecast {
  Estimates extra;
  P mix{};
  const P& mass(int k)const{
    if(k==Learned)return extra.fresh;
    if(k==Direct)return extra.bright;
    if(k==Combined)return mix;
    return prob[k];
  }
  Full(const View& v,const Context& c,const lane::Skyline& g,int i,const Belief& prior):
    Forecast(prior.before(v,c,g,i,frontier::predict(v,c,i,c.distinct))){
    if(reader){
      Symbols x;x.fill(v,c,g,i,*this);
      extra=reader->predict(x);
      for(int t=0;t<=known;++t)mix[t]=.8*extra.fresh[t]+.2*prob[Online][t];
    }
  }
};
enum Bucket { Overall,Pile,Bright,Need,Strained,Buckets };
constexpr const char* title[Buckets]={"all","pile","bright","pair","pressure"};
struct Metrics {
  int total=0,top=0,third=0;
  double loss=0,score=0,p=0,error=0;
  void take(const Full& f,int t,int k){
    const auto& a=f.mass(k);
    ++total;
    top+=std::max_element(a.begin(),a.begin()+f.known+1)-a.begin()==t;
    loss-=std::log(a[t]);
    for(int j=0;j<=f.known;++j)score+=(a[j]-(j==t))*(a[j]-(j==t));
    third+=f.needed[t];
    double chance=0;
    for(int j=0;j<f.known;++j)if(f.needed[j])chance+=a[j];
    p+=chance;
    error+=(chance-f.needed[t])*(chance-f.needed[t]);
  }
};
struct Result {
  int won=0,actions=0,blindChoices=0,possible=0,contrast=0;
  std::array<int,Limit> found{},switches{};
  Metrics rates[Limit][Buckets]{};
  void observe(const Full& f,int t,bool bright,int occupancy){
    for(int k=0;k<models();++k){
      auto& q=rates[k];
      q[Overall].take(f,t,k);
      if(f.pile)q[Pile].take(f,t,k);
      if(bright)q[Bright].take(f,t,k);
      if(f.held&&bright)q[Need].take(f,t,k);
      if(f.held&&bright&&occupancy>=5)q[Strained].take(f,t,k);
    }
  }
  void write(int i,std::ostream& out)const{
    for(int k=0;k<models();++k){
      out<<i<<','<<identify(k)<<','<<won<<','<<actions<<','<<blindChoices<<','<<possible<<','
         <<contrast<<','<<found[k]<<','<<switches[k];
      for(auto& r:rates[k])
        out<<','<<r.total<<','<<r.top<<','<<r.loss<<','<<r.score<<','<<r.third<<','<<r.p<<','<<r.error;
      out<<'\n';
    }
  }
};
struct Simulator {
  const lane::PolicyInput& player;
  Level level,display;
  State s;
  std::array<int,MAXT> name;
  int distinct=0;
  std::vector<int> observed;
  Result tally;
  Belief knowledge;
  Simulator(const lane::PolicyInput& policy,const fs::path& path):player(policy){
    std::ifstream f(path);
    Pos p;int k;
    while(f>>p.x>>p.y>>p.z>>k){
      if(k<0||k>=MAXT-1)throw std::runtime_error("type");
      level.b.pos.push_back(p);level.type.push_back(k);
    }
    if(!f.eof()||level.type.empty()||level.type.size()>MAXN)throw std::runtime_error("input");
    level.b.build();display.b=level.b;s=fresh(level);
    name.fill(-1);
  }
  View publicView(){
    for(int i=0;i<level.b.n;++i)if(s.type[i]==UNKNOWN&&level.b.visible(i,s.gone)>=SEEN){
      int& t=name[level.type[i]];
      if(t<0)t=distinct++;
      s.type[i]=t;
    }
    display.type=s.type;
    return screen(display,s,observed);
  }
  // Commit every recommendation before the evaluator opens either stack.
  void judgePiles(const View& v,const Context& context,const lane::Skyline& g){
    if(g.q.slot<3||g.q.slot>=CAP-1||g.q.hit||!g.q.pairs)return;
    std::vector<int> options;
    for(int i=0;i<g.n;++i)if(v.lit[i]&&v.pile[i]>0)options.push_back(i);
    if(options.size()<2)return;
    std::array<double,Limit> best{};best.fill(-1.);
    std::array<int,Limit> proposed{};
    for(int x:options){
      Full f(v,context,g,x,knowledge);
      for(int k=0;k<models();++k){
        double pass=0;
        for(int t=0;t<distinct;++t)if(g.q.held[t]==2)pass+=f.mass(k)[t];
        if(pass>best[k])best[k]=pass,proposed[k]=x;
      }
    }
    ++tally.blindChoices;
    int hits=0;
    for(int x:options){
      int gone=observed[x];
      s.gone[gone]=1;
      bool hit=false;
      for(int i=0;i<level.b.n;++i)if(s.type[i]==UNKNOWN&&level.b.visible(i,s.gone)==1){
        int t=name[level.type[i]];
        if(t>=0&&g.q.held[t]==2)hit=true;
      }
      s.gone[gone]=0;
      if(hit){
        ++hits;
        for(int k=0;k<models();++k)tally.found[k]+=proposed[k]==x;
      }
    }
    for(int k=0;k<models();++k)tally.switches[k]+=proposed[k]!=proposed[Front];
    tally.possible+=hits>0;
    tally.contrast+=hits>0&&hits<int(options.size());
  }
  Result play(){
    while(tally.actions<level.b.n){
      auto v=publicView();
      std::vector<Candidate> output;
      if(!player.flow.rank(v,std::max(distinct,15),player,output)){
        if(v.bar.size()!=6)throw std::logic_error("no chosen card");
        break;
      }
      int x=output.front().tile;
      lane::Skyline g;
      if(!g.read(v,std::max(distinct,15)))throw std::logic_error("unexpected graph");
      Context c(v,std::max(distinct,15)+1);
      if(distinct!=c.distinct)throw std::logic_error("missing symbol");
      Full f(v,c,g,x,knowledge);
      judgePiles(v,c,g);
      int gone=observed[x],slots=int(s.bar.size());
      if(!v.lit[x]||s.gone[gone]||level.b.visible(gone,s.gone)!=1)throw std::logic_error("tap");
      s.gone[gone]=1;
      s.bar.push_back(0);bool cleared=insertBar(s.bar.data(),slots,s.type[gone]);
      if(slots>=CAP)throw std::logic_error("overflow");
      s.last=cleared?-1:gone;s.bar.resize(slots);
      ++tally.actions;
      // The batch consists only of icons that the next screen discloses.
      // All are scored against the pre-action prediction, including new IDs.
      std::vector<int> batch;
      for(int i=0;i<level.b.n;++i)if(s.type[i]==UNKNOWN){
        double visible=level.b.visible(i,s.gone);
        if(visible<SEEN)continue;
        int t=name[level.type[i]];if(t<0)t=distinct;
        tally.observe(f,t,visible==1.,slots);
        batch.push_back(t);
      }
      for(int t:batch)knowledge.learn(f,t);
    }
    tally.won=tally.actions==level.b.n;
    if((tally.won&&!s.bar.empty())||tally.rates[Front][Overall].total!=knowledge.seen)
      throw std::logic_error("partial result");
    return tally;
  }
};
} // namespace survey
int main(int argc,char** argv){
  using namespace survey;
  if(argc!=5&&argc!=6){std::cerr<<"dir ids output jobs [reader]\n";return 1;}
  if(argc==6){
    reader=std::make_unique<SymbolNet>();
    if(!reader->load(argv[5]))return 5;
  }
  std::ifstream list(argv[2]);int value;
  std::vector<int> ids;while(list>>value)ids.push_back(value);
  const int threads=std::stoi(argv[4]);
  if(!list.eof()||ids.empty()||fs::exists(argv[3])||threads<1||threads>32)return 2;
  auto player=std::make_unique<lane::PolicyInput>();player->load();
  if(player->flow.chain)throw std::logic_error("one click per screen only");
  std::ofstream out(argv[3]);
  out<<std::setprecision(12)<<"case,model,win,steps,queries,available,distinct,found,changed";
  for(auto b:title)for(auto m:{"n","right","log","brier","third","mass","error"})out<<','<<b<<'_'<<m;
  out<<'\n';
  int success=0,reveals=0,choices=0;
  for(size_t block=0;block<ids.size();block+=80){
    int n=std::min(80,int(ids.size()-block));
    std::vector<Result> summary(n);
    share(threads,n,[&](int j){
      Simulator game(*player,fs::path(argv[1])/(std::to_string(ids[block+j])+".txt"));
      summary[j]=game.play();
    });
    for(int j=0;j<n;++j){
      auto& q=summary[j];
      q.write(ids[block+j],out);
      success+=q.won;reveals+=q.rates[Front][Overall].total;choices+=q.blindChoices;
    }
    out.flush();
    std::cout<<block+n<<" games "<<success<<" won "<<reveals<<" reveals "<<choices<<" pile pairs\n"<<std::flush;
  }
  out.close();return out?0:3;
}
