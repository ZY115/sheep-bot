// Paired counterfactual play and exact full-information certificates.
// Training deals only. Commit the behavior trajectory and the features for
// every option before any outcome is attached. Never send truth to the actor.
#include "screen.hpp"
#include "observed.hpp"
#include "diverse.hpp"
#include "../certificate.hpp"
#include <filesystem>
#include <iostream>
using namespace sheep;
namespace experiment {
using Check=certificate::Judge;
using lane::RiskInputs;
struct PlayerState {
  State s;
  std::array<int,MAXT> name{};
  int distinct=0,used=0,hits=0;
  void tap(int i){
    int n=int(s.bar.size()),t=s.type[i];
    if(s.gone[i]||t==UNKNOWN||n>=CAP)throw std::logic_error("tap");
    s.gone[i]=1;s.bar.push_back(0);
    bool hit=insertBar(s.bar.data(),n,t);
    if(n>=CAP)throw std::logic_error("bar");
    s.last=hit?-1:i;s.bar.resize(n);hits+=hit;++used;
  }
};
struct Public {
  View v;
  std::vector<int> ids;
  int kinds;
};
struct Frame {
  PlayerState before;
  std::vector<int> targets;
  RiskInputs info;
  int selected;
};
struct Example {
  int game,used,size,maximum,chosen,remaining,bar,actual;
};
struct Row {
  int16_t disclosed,feasible,clears,taps,won,finished;
  _Float16 x[RiskInputs::N];
};
static_assert(sizeof(Row)==524);
struct Output {
  std::vector<Example> events;
  std::vector<Row> rows;
  int win=0,decisions=0,uncertain=0,alternatives=0,forced=0,regret=0,recovery=0,actualRecovery=0;
  int live=0,dead=0,unknown=0,fully=0;
  int64_t labels=0,nodes=0;
};

struct World {
  const lane::PolicyInput& policy;
  Level real,display;
  std::vector<int> behavior;
  std::vector<Frame> sessions;
  World(const lane::PolicyInput& p,Rng& r):policy(p),real(practice::diversified(r)){display.b=real.b;}
  World(const lane::PolicyInput& p,Level&& l):policy(p),real(std::move(l)){display.b=real.b;}
  void observe(PlayerState& a,Public& x){
    State& s=a.s;
    for(int i=0;i<real.b.n;++i)if(s.type[i]==UNKNOWN&&real.b.visible(i,s.gone)>=SEEN){
      auto& name=a.name[real.type[i]];
      if(name<0)name=a.distinct++;
      s.type[i]=name;
    }
    display.type=s.type;
    x.v=screen(display,s,x.ids);x.kinds=std::max(15,a.distinct);
  }
  int choose(const Public& x)const{
    std::vector<Candidate> c;
    if(!policy.flow.rank(x.v,x.kinds,policy,c)){
      if(x.v.bar.size()!=CAP-1)throw std::logic_error("no valid action");
      return -1;
    }
    return c.front().tile;
  }
  bool freeze(const Public& x,const PlayerState& a,int choice,Output& output){
    const auto& v=x.v;
    if(v.bar.size()<2||v.pos.size()>64)return false;
    lane::Skyline graph;
    if(!graph.read(v,x.kinds))return false;
    std::vector<int> legal;
    for(int i=0;i<graph.n;++i)if(v.lit[i]&&(v.bar.size()<6||graph.q.held[v.type[i]]==2))legal.push_back(i);
    if(legal.size()<2||legal.size()>lane::A)return false;
    std::vector<lane::Moments> features;
    auto shown=v;
    for(int i=0;i<graph.n;++i)shown.pos[i].z=-graph.depth[i];
    for(int i=graph.n;i<graph.m;++i)shown.past[i-graph.n].z=-graph.depth[i];
    if(!graph.extract(shown,legal,features))throw std::logic_error("view");
    if(policy.restore)policy.estimator.correct(features,policy.restore,policy.gain);
    const auto logits=lane::Flow::score(policy.model,features);
    RiskInputs inputs;
    if(!inputs.collect(v,graph,legal,features,logits))return false;
    auto selected=std::find(legal.begin(),legal.end(),choice);
    if(selected==legal.end())throw std::logic_error("wrong action set");
    int pick=int(selected-legal.begin());
    auto& f=sessions.emplace_back();
    f.info=std::move(inputs);
    f.before=a;f.selected=pick;
    for(int i:legal)f.targets.push_back(x.ids[i]);
    ++output.uncertain;
    return true;
  }
  void play(Output& output,Rng& random,int rate){
    PlayerState a;
    a.s=fresh(real);a.name.fill(-1);
    Public x;
    while(a.used<real.b.n){
      observe(a,x);
      int j=choose(x);
      if(j<0)break;
      ++output.decisions;
      if(random.below(100)<rate)freeze(x,a,j,output);
      int i=x.ids[j];
      behavior.push_back(i);a.tap(i);
    }
    output.win=a.used==real.b.n;
    if(output.win&&!a.s.bar.empty())throw std::logic_error("not cleared");
  }
  std::unique_ptr<Check> judge() const {
    std::vector<certificate::Tile> cards;
    for(int i=0;i<real.b.n;++i){
      auto p=real.b.pos[i];cards.push_back({p.x,p.y,p.z,real.type[i]});
    }
    return std::make_unique<Check>(cards,1024);
  }

  void label(Output& output,int game,int horizon,int limit,int count){
    if(sessions.empty())return;
    auto checker=judge();
    auto& q=*checker;
    q.guide=limit?8:0;
    auto current=q.start;
    int cursor=0;
    if(output.win){
      std::vector<int> seq;
      for(int i:behavior)seq.push_back(q.order[i]);
      q.remember(current,seq);
    }
    for(auto& f:sessions){
      auto& a=f.before;
      while(cursor<a.used)current=q.step(current,q.order[behavior[cursor++]]);
      const int size=int(f.targets.size());
      auto& info=f.info;
      const int level=info.maximum;
      if(current.tray!=int(a.s.bar.size()))throw std::runtime_error("prefix tray");
      output.events.push_back({game,a.used,size,level,info.best,real.b.n-a.used,current.tray,f.selected});
      bool all=true,recover=false;
      std::vector<int> rank(size);std::iota(rank.begin(),rank.end(),0);
      std::stable_sort(rank.begin(),rank.end(),[&](int i,int j){
        return info.rows[i][233]>info.rows[j][233];
      });
      int better=0;
      for(int j=0;j<size;++j){
        Row& row=output.rows.emplace_back();
        row.disclosed=int16_t(info.known[j]);
        row.feasible=row.clears=row.taps=row.won=row.finished=-1;
        for(int k=0;k<RiskInputs::N;k++)row.x[k]=_Float16(info.rows[j][k]);
        if(info.known[j]/8!=level)continue;
        ++output.alternatives;
        const int first=f.targets[j],i=q.order[first];
        const bool firstChoice=f.selected==j;
        int place=0;
        if(count)for(int h:rank){
          if(h==j)break;
          place+=info.known[h]/8==level;
        }
        const bool rollout=!count||place<count||firstChoice;
        auto after=q.step(current,i);
        bool won=false;
        if(rollout){
          ++output.forced;
          Public x;
          PlayerState branch=a;
          int target=first;
          std::vector<int> route;
          while(target>=0){
            branch.tap(target);
            route.push_back(q.order[target]);
            if(branch.used==real.b.n)break;
            if(horizon>0&&branch.used-a.used>=horizon)break;
            observe(branch,x);
            int p=choose(x);
            target=p<0?-1:x.ids[p];
            if(firstChoice){
              int expected=branch.used<int(behavior.size())?behavior[branch.used]:-1;
              if(target!=expected)throw std::logic_error("non-reproducible policy");
            }
          }
          row.clears=int16_t(branch.hits-a.hits);row.taps=int16_t(branch.used-a.used);
          won=branch.used==real.b.n;
          row.finished=int16_t(won||target<0);
          row.won=row.finished?int16_t(won):-1;
          if(firstChoice&&row.finished&&won!=bool(output.win))throw std::logic_error("branch mismatch");
          if(won){
            if(!branch.s.bar.empty())throw std::logic_error("uncleared continuation");
            q.remember(current,route);recover=true;
          }
        }
        int proof=won?1:q.moveFirst(current,i)?1:limit?int(q.solve(after,limit)):-1;
        if(proof==0&&won)throw std::logic_error("invalid certificate");
        row.feasible=int16_t(proof);output.live+=proof==1;output.dead+=proof==0;
        output.unknown+=proof<0;all&=proof>=0;better+=proof==1;
      }
      const Row& best=output.rows[output.rows.size()-size+info.best];
      output.regret+=better>0&&best.feasible==0;
      // "flips" in earlier files uses the public tiebreaker. The actual
      // behavior can differ after additional policy checks. Keep both.
      output.recovery+=recover&&best.won==0;
      output.actualRecovery+=recover&&!output.win;
      output.fully+=all;
    }
    output.nodes=q.nodes+q.expanded;output.labels=q.verified;
  }
};
} // namespace experiment

#ifndef STUDY_CONTINUATION_ONLY
int main(int argc,char** argv){
  using namespace experiment;
  if(argc!=9){std::cerr<<"directory games start jobs sample_percent horizon proof_nodes top_k\n";return 2;}
  std::filesystem::path dir=argv[1];
  int n=std::stoi(argv[2]),workers=std::stoi(argv[4]),rate=std::stoi(argv[5]);
  int horizon=std::stoi(argv[6]),limit=std::stoi(argv[7]),count=std::stoi(argv[8]);
  uint64_t seed=std::stoull(argv[3]);
  if(n<1||workers<1||workers>32||rate<1||rate>100||horizon<0||limit<0||count<0)return 3;
  auto actor=std::make_unique<lane::PolicyInput>();
  actor->load();
  auto& flow=actor->flow;
  if(flow.pair||flow.lens||flow.risk||flow.chain||flow.messages||flow.pace||
     actor->model.tactical||!actor->model.publicInputs||flow.horizon!=3||flow.kind!=1)
    throw std::runtime_error("expected single 192-column unmodified frontier actor");
  if(!std::filesystem::create_directories(dir))return 4;
  std::ofstream pos(dir/"positions",std::ios::binary),data(dir/"choices",std::ios::binary),csv(dir/"cases.csv");
  csv<<"case,win,steps,questions,actions,branches,live,dead,unknown,complete,regret,flips,states,proofs,actual_flips\n";
  int64_t steps=0,events=0,branches=0,full=0,regret=0,changed=0,win=0,nodes=0;
  for(int i=0;i<n;i+=64){
    int m=std::min(n-i,64);
    std::vector<Output> batch(m);
    share(workers,m,[&](int j){
      Rng r(seed+i+j),draw(seed+783199+i+j);World w(*actor,r);
      w.play(batch[j],draw,rate);w.label(batch[j],i+j,horizon,limit,count);
    });
    for(int j=0;j<m;++j){
      auto& a=batch[j];
      pos.write(reinterpret_cast<const char*>(a.events.data()),a.events.size()*sizeof(Example));
      data.write(reinterpret_cast<const char*>(a.rows.data()),a.rows.size()*sizeof(Row));
      csv<<i+j<<','<<a.win<<','<<a.decisions<<','<<a.uncertain<<','<<a.alternatives<<','
         <<a.forced<<','<<a.live<<','<<a.dead<<','<<a.unknown<<','<<a.fully<<','<<a.regret<<','
         <<a.recovery<<','<<a.nodes<<','<<a.labels<<','<<a.actualRecovery<<'\n';
      win+=a.win;steps+=a.decisions;events+=a.uncertain;branches+=a.forced;full+=a.fully;
      regret+=a.regret;changed+=a.actualRecovery;nodes+=a.nodes;
    }
    if(i==0||(i+m)%512==0||i+m==n){
      csv.flush();pos.flush();data.flush();
      std::cout<<i+m<<" games "<<win<<" wins "<<steps<<" decisions "<<events<<" questions "
               <<branches<<" continuations "<<full<<" exact "<<regret<<" avoidable "<<changed
               <<" alternative wins "<<nodes<<" states"<<std::endl;
    }
  }
  csv.close();pos.close();data.close();return csv&&pos&&data?0:5;
}
#endif
