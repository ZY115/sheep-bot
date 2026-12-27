// A switch changes one click. Play the rest of each branch with the
// very same 2:1 policy. A full replay audit checks the memoized shortcut.
#define STUDY_SWEEP_ONLY
#include "duals.cpp"
#include "proposals.hpp"

namespace decisions {
using namespace switches;
using lane::Proposals;
struct Entry {
  int game,after,shown,tray,size,options,clears;
  int steps[3],hits[3],join[3];
};
struct Columns {
  _Float16 x[3][256];
};
static_assert(sizeof(Entry)==64&&sizeof(Columns)==1536);
struct Batch {
  Trace result;
  std::vector<Columns> features;
  std::vector<Entry> returns;
};
struct Play:Experiment {
  using Experiment::Experiment;
  // This function receives only the public observation.
  int prepare(const Public& x,Proposals& p,std::vector<int>& legal)const{
    const auto& v=x.v;
    lane::Skyline g;
    if(!g.read(v,x.kinds)){
      if(g.q.open&&g.q.slot==6&&!g.q.hit)return -1;
      throw std::logic_error("scene");
    }
    for(int i=0;i<g.n;++i)
      if(v.lit[i]&&(g.q.held[v.type[i]]==2||g.q.slot<CAP-1))legal.push_back(i);
    if(legal.empty())return -1;
    if(legal.size()==1)return legal[0];
    std::vector<lane::Moments> rows;
    auto view=v;
    for(int i=0;i<g.n;++i)view.pos[i].z=-g.depth[i];
    for(int i=g.n;i<g.m;++i)view.past[i-g.n].z=-g.depth[i];
    if(!g.extract(view,legal,rows))throw std::logic_error("cannot project");
    lane::Space space{};
    space.read(v,g);
    for(size_t i=0;i<legal.size();++i)space.describePick(legal[i],rows[i].proof);
    policy.estimator.correct(rows,policy.restore,policy.gain);
    auto a=lane::Flow::score(policy.model,rows);
    auto b=lane::Flow::score(policy.flow.other,rows);
    auto u=a,w=b;
    lane::Flow::scale(u,policy.temperature,0);lane::Flow::scale(w,policy.temperature,0);
    for(size_t i=0;i<a.size();++i)u[i]=float((u[i]+.5*w[i])/1.5);
    p.prepare(v,g,legal,rows,a,b,u);
    return legal[p.idx[0]];
  }
  void collect(int id,Batch& batch,bool audit){
    auto& t=batch.result;t.n=real.b.n;
    PlayerState s;
    s.s=fresh(real);s.name.fill(-1);
    Public x;
    record.reserve(t.n+1);
    for(;;){
      observe(s,x);record.push_back(s);
      if(s.used==t.n)break;
      std::vector<int> legal;
      Proposals p;
      int selected=prepare(x,p,legal);
      if(audit&&choose(x)!=selected)throw std::logic_error("baseline ranking mismatch");
      if(selected<0){
        if(s.s.bar.size()!=6)throw std::logic_error("early end");
        break;
      }
      if(p.size>1){
        auto& site=t.pending.emplace_back(switches::Site{id,s.used,int(legal.size()),p.size,
                      int(s.s.bar.size()),int(x.ids.size()),x.v.type[selected],s.hits});
        auto& c=batch.features.emplace_back(Columns{});
        for(int k=0;k<p.size;++k){
          int v=legal[p.idx[k]];
          site.moves[k]=Move{k,v,x.ids[v]};
          for(int j=0;j<256;++j)c.x[k][j]=_Float16(p.values[k][j]);
        }
      }
      int i=x.ids[selected];
      if(real.b.visible(i,s.s.gone)!=1)throw std::logic_error("blocked selection");
      t.path=t.path*0x9e3779b97f4a7c15ull+std::uint64_t(i+1);
      behavior.push_back(i);s.tap(i);
    }
    t.steps=s.used;t.win=s.used==t.n;
    if(t.win&&!s.s.bar.empty())throw std::logic_error("win");
    for(auto& q:t.pending){
      auto& e=batch.returns.emplace_back(Entry{q.game,q.after,q.faces,q.tray,q.count,q.options,q.got});
      bool changed=false;
      for(int k=0;k<q.count;++k){
        auto& m=q.moves[k];
        if(!k){
          if(m.judge!=behavior.at(q.after))throw std::logic_error("different anchor");
          m.steps=t.steps;m.hits=s.hits;
        }else{
          contender(q,m,true);
          ++t.tests;t.merged+=m.join>=0;
          changed|=(m.steps==t.n)!=bool(t.win);
        }
        if(audit){
          auto test=m;test.join=-1;
          contender(q,test,false);
          if(test.steps!=m.steps||test.hits!=m.hits)throw std::logic_error("memo replay failed");
        }
        e.steps[k]=m.steps;e.hits[k]=m.hits;e.join[k]=m.join;
      }
      t.mixed+=changed;t.flipped|=changed;
    }
  }
};
} // namespace decisions

int main(int argc,char** argv){
  using namespace decisions;
  if(argc!=6){std::cerr<<"folder games seed workers number_to_audit\n";return 2;}
  fs::path dest=argv[1];int games=std::stoi(argv[2]),jobs=std::stoi(argv[4]),audit=std::stoi(argv[5]);
  uint64_t base=std::stoull(argv[3]);
  auto p=std::make_unique<lane::PolicyInput>();p->load();
  const auto& f=p->flow;
  if(!f.pair||!f.correctAll||f.trio||f.router||f.pivot.model||f.draw.mode||f.ratio!=.5||f.merger||!p->model.capacity||
     !f.other.publicInputs||f.other.tactical||p->restore!=1||p->gain!=1||p->temperature!=1.3||
     f.settle.rule||f.capacityMode||f.horizon||f.chain||f.veto||f.lens||f.pace||f.cascade.rule||
     f.advice.reader||f.messages||f.risk||f.alternative.model)
    throw std::logic_error("expected the frozen two-player policy");
  if(games<=0||jobs<1||jobs>32||audit<0||audit>games||!fs::create_directories(dest))return 3;
  std::ofstream params(dest/"params.json"),data(dest/"columns",std::ios::binary),
    outcomes(dest/"outcomes",std::ios::binary),table(dest/"cases.csv");
  params<<"{\"games\":"<<games<<",\"seed\":"<<base<<",\"jobs\":"<<jobs<<",\"audit\":"<<audit<<"}\n";
  params.close();
  table<<"case,n,win,steps,path,sites,alternatives,merged,mixed,changed\n";
  int wins=0,count=0,tries=0,joins=0,diff=0,recover=0,cost=0;
  for(int i=0;i<games;i+=32){
    int m=std::min(32,games-i);
    std::vector<Batch> b(m);
    share(jobs,m,[&](int j){
      Rng gen(base+i+j);
      Play play(*p,gen);
      play.collect(i+j,b[j],i+j<audit);
    });
    for(int j=0;j<m;++j){
      auto& e=b[j];auto& t=e.result;
      int n=int(t.pending.size());
      if(int(e.features.size())!=n||int(e.returns.size())!=n)throw std::logic_error("row mismatch");
      if(n){
        data.write(reinterpret_cast<const char*>(e.features.data()),n*sizeof(Columns));
        outcomes.write(reinterpret_cast<const char*>(e.returns.data()),n*sizeof(Entry));
      }
      table<<i+j<<','<<t.n<<','<<t.win<<','<<t.steps<<','<<t.path<<','<<n<<','<<t.tests<<','
           <<t.merged<<','<<t.mixed<<','<<t.flipped<<'\n';
      wins+=t.win;count+=n;tries+=t.tests;joins+=t.merged;diff+=t.mixed;
      recover+=!t.win&&t.flipped;cost+=t.win&&t.flipped;
    }
    if(!i||(i+m)%256==0||i+m==games){
      data.flush();outcomes.flush();table.flush();
      if(!data||!outcomes||!table)throw std::logic_error("failed to write");
      std::cout<<i+m<<" games "<<wins<<" won "<<count<<" sites "<<tries<<" tested "<<joins<<" joined "
               <<diff<<" different "<<recover<<" recoverable "<<cost<<" at risk"<<std::endl;
    }
  }
  data.close();outcomes.close();table.close();
  return data&&outcomes&&table?0:4;
}
