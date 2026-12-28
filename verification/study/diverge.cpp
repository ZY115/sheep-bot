// First divergence and both crossed continuations from that same public
// state. This is a diagnostic only: the two policies run unmodified.
#define STUDY_TRACE_ONLY
#include "branches_policy.cpp"

namespace audit {
using namespace field;
using lane::Frontier;
using lane::Space;
struct Route {
  Study game;
  std::uint64_t path=0;
  int steps=0;
  Route(int i,Level l,const lane::PolicyInput& p):game(i,std::move(l),p){}
  void play(PlayerState& a,int u){
    if(game.real.b.visible(u,a.s.gone)!=1)throw std::logic_error("invalid move");
    path=path*0x9e3779b97f4a7c15ull+std::uint64_t(u+1);
    a.tap(u);
    steps=a.used;
  }
  void finish(PlayerState a,int u){
    Public state;
    while(u>=0){
      play(a,u);
      if(a.used==game.real.b.n){
        if(!a.s.bar.empty())throw std::logic_error("tray");
        return;
      }
      game.observe(a,state);
      int i=game.choose(state);
      u=i<0?-1:state.ids[i];
    }
  }
};
int groups(Space& window,int i,int reserve){
  float x[32];
  window.describePick(i,x);
  if(!x[27])return -1;
  return int(x[3*reserve]+x[3*reserve+1]+x[3*reserve+2]);
}

std::string examine(int id,Level level,const lane::PolicyInput& p,const lane::PolicyInput& q){
  Route base(id,level,p),test(id,std::move(level),q);
  PlayerState a=base.game.start();
  Public state;
  std::ostringstream out;
  out<<id<<','<<base.game.real.b.n<<',';
  while(a.used<base.game.real.b.n){
    base.game.observe(a,state);
    const auto& v=state.v;
    int b=base.game.choose(state),c=test.game.choose(state);
    if(b<0||c<0){
      if(b!=c)throw std::logic_error("terminal disagreement");
      break;
    }
    int i=state.ids[b],j=state.ids[c];
    if(i!=j){
      lane::Skyline sky;
      if(!sky.read(v,state.kinds))throw std::logic_error("bad view");
      Space table{};
      bool enough=table.read(v,sky);
      std::vector<Candidate> raw;
      auto plain=p.flow;
      plain.horizon=0;
      plain.capacityMode=0;
      if(!plain.rank(v,state.kinds,p,raw))throw std::logic_error("missing ranks");
      int chosen=raw[0].tile;
      auto rank=[&](int k){
        for(int r=0;r<int(raw.size());++r)if(raw[r].tile==k)return 1+r;
        throw std::logic_error("move");
      };
      // Replay the protection call's node accounting in visible row order.
      Frontier limited,large,lit;
      bool tight=false;
      if(limited.prepare(v,sky,3,p.flow.effort)&&sky.q.slot>=p.flow.pressure&&sky.q.slot<6){
        if(limited.first(chosen)/8<3)
          for(int u=0;u<sky.n;++u)if(v.lit[u]&&!limited.first(u))break;
        tight=limited.exhausted;
      }
      int confirmed=0;
      bool bright=lit.prepare(v,sky,3,20000,true);
      if(large.prepare(v,sky,3,40000)&&enough){
        for(auto o:raw){
          int s=large.first(o.tile);
          if(!s)break;
          if(s/8!=groups(table,o.tile,0))throw std::logic_error("certificate disagreement");
          ++confirmed;
        }
      }
      Frontier closure;
      lane::Clearance joint{};
      bool paid=closure.prepare(v,sky,3,0)&&joint.compute(closure,11-sky.q.slot,768);
      auto describe=[&](int k){
        int score=bright?lit.first(k):0;
        out<<','<<state.ids[k]<<','<<rank(k)<<','<<v.type[k]<<','<<sky.q.held[v.type[k]]
           <<','<<v.pile[k]<<','<<sky.height[k]<<','<<lane::Flow::change(v,k)
           <<','<<(score?score/8:-1)<<','<<groups(table,k,0)<<','<<groups(table,k,1)<<','<<groups(table,k,2);
        auto& label=sky.option[k];
        int opens=0,hidden=0;
        for(int d=0;d<label.n;++d)if(label.blockers[d]==1){
          ++opens;hidden+=!label.visible[d];
        }
        out<<','<<opens<<','<<hidden<<','<<raw[rank(k)-1].prior
           <<','<<(paid?joint.oldBy(k):-1)<<','<<(paid?joint.paidBy(k):-1)
           <<','<<(paid?int(joint.reward(k,3)):-1)<<','<<(paid?int(joint.reward(k,4)):-1)
           <<','<<(paid?joint.hitsBy(k):-1);
      };
      out<<a.used<<','<<sky.n<<','<<sky.q.slot<<','<<sky.q.open<<','<<sky.q.group<<','<<sky.q.hit
         <<','<<tight<<','<<int(enough)<<','<<confirmed<<','<<state.ids[chosen];
      describe(b);describe(c);
      // Both decisions have already been made. Only now ask which of
      // the four continuations can reach an empty tray.
      int firstOnly=base.game.follow(a,j);
      int laterOnly=test.game.follow(a,i);
      base.finish(a,i);
      test.finish(a,j);
      out<<','<<firstOnly<<','<<laterOnly;
      out<<','<<base.steps<<','<<test.steps<<','<<base.path<<','<<test.path;
      return out.str();
    }
    base.play(a,i);
    test.path=base.path;test.steps=base.steps;
  }
  throw std::logic_error("requested a case with the same path");
}
} // namespace audit
int main(int argc,char** argv){
  using namespace audit;
  if(argc!=8){std::cerr<<"dataset ids dest workers reference height method\n";return 1;}
  fs::path src=argv[1],target=argv[3];
  if(fs::exists(target))return 2;
  int jobs=std::stoi(argv[4]);
  auto p=std::make_unique<lane::PolicyInput>(),q=std::make_unique<lane::PolicyInput>();
  if(!p->model.load(argv[5])||!p->estimator.load(argv[6])||jobs<1||jobs>32)return 3;
  p->restore=1;
  p->flow.horizon=3;p->flow.kind=1;p->flow.bonus=30.;
  if(std::string(argv[7])=="space"){
    p->flow.horizon=0;p->flow.pressure=0;p->flow.capacityMode=1;
  }else if(std::string(argv[7])!="public")return 6;
  q->load();
  if(q->flow.chain||q->flow.advice.reader||q->flow.lens)
    throw std::logic_error("single-step public control required");
  std::vector<int> ids;
  std::ifstream input(argv[2]);
  int id;
  while(input>>id)ids.push_back(id);
  if(!input.eof()||ids.empty())return 4;
  std::ofstream dest(target);
  dest<<"case,n,after,known,tray,open,groups,hit,limit,supported,verified,raw";
  for(auto tag:{"old","new"})for(auto column:{"tile","rank","suit","held","pile","height","change",
                                                 "bright","seven","six","five","opens","hidden","prior",
                                                 "release","paid","targets","variety","hits"})dest<<','<<tag<<'_'<<column;
  dest<<",first_only,later_only,base,trial,basepath,trialpath\n";
  for(int k=0;k<int(ids.size());k+=32){
    int count=std::min(32,int(ids.size())-k);
    std::vector<std::string> rows(count);
    share(jobs,count,[&](int j){
      int i=ids[k+j];
      rows[j]=examine(i,load(src/(std::to_string(i)+".txt")),*p,*q);
    });
    for(auto& row:rows)dest<<row<<'\n';
  }
  dest.close();
  std::cout<<ids.size()<<" diverging trajectories checked\n";
  return dest?0:5;
}
