// Two-stage diagnostic. Stage one commits a public trajectory exactly as
// played. Stage two reuses that trajectory to ask where a single deviation
// could still have won with the SAME observation-only continuation policy.
#define STUDY_CONTINUATION_ONLY
#include "gpu/after.cpp"
#include <iomanip>
#include <sstream>
#include <map>
#include <set>
namespace field {
using namespace experiment;
namespace fs=std::filesystem;
struct Trace {
  int id,n,steps=0,win=0,calls=0,saved=0,probes=0,wins=0;
  uint64_t path=0;
};
Level load(const fs::path& file){
  std::ifstream f(file);
  Level l;int t;Pos p;
  while(f>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
  if(!f.eof()||l.type.empty()||l.type.size()>MAXN)throw std::runtime_error("board");
  l.b.build();return l;
}
struct Study:World {
  Trace trace;
  explicit Study(int i,Level board,const lane::PolicyInput& p):
      World(p,std::move(board)),trace{.id=i,.n=real.b.n}{}
  PlayerState start(){
    PlayerState a;a.s=fresh(real);a.name.fill(-1);return a;
  }
  int follow(const PlayerState& at,int first){
    PlayerState branch=at;
    int next=first;
    Public v;
    while(next>=0){
      if(real.b.visible(next,branch.s.gone)!=1)throw std::logic_error("blocked");
      branch.tap(next);
      if(branch.used==real.b.n){
        if(!branch.s.bar.empty())throw std::logic_error("false win");
        return real.b.n;
      }
      observe(branch,v);
      int u=choose(v);next=u<0?-1:v.ids[u];
    }
    if(branch.s.bar.size()!=CAP-1)throw std::logic_error("early failure");
    return branch.used;
  }
  void alternatives(const Public& v,const PlayerState& a,int pivot,int width,int expected,
                    std::vector<Candidate> ranked,std::ostream& output){
    auto& g=v.v;
    if(ranked.empty())throw std::logic_error("empty set");
    lane::Skyline graph;
    if(!graph.read(g,v.kinds))throw std::logic_error("observation");
    lane::Frontier closed,bright;
    bool supported=closed.prepare(g,graph,3,4096)&&bright.prepare(g,graph,3,4096,true);
    const int pick=ranked.front().tile;
    const auto& q=graph.q;
    auto raw=policy.flow;raw.horizon=0;
    std::vector<Candidate> logits;
    if(!raw.rank(g,v.kinds,policy,logits)||logits.size()!=ranked.size())
      throw std::logic_error("ranking");
    struct Question {
      int move,rawRank,visibility,confirm,unlocked,opens,repeat,exposes,depth;
      float rawPrior;
    };
    std::vector<Question> frozen;
    int best=-1;
    for(auto& c:ranked){
      int i=c.tile,t=g.type[i];
      auto it=std::find_if(logits.begin(),logits.end(),[&](auto& x){return x.tile==i;});
      if(it==logits.end())throw std::logic_error("no match");
      int see=supported?closed.first(i):0,lit=supported?bright.first(i):0;
      int opens=0,known=0;
      for(int k=0;k<graph.option[i].n;++k){
        opens+=graph.option[i].blockers[k]==1;
        known+=graph.option[i].blockers[k]==1&&graph.option[i].visible[k];
      }
      best=std::max(best,see/8);
      frozen.push_back({i,1+int(it-logits.begin()),see,lit,opens,known,q.held[t],lane::Flow::change(g,i),graph.height[i],it->prior});
    }
    bool certain=supported&&!closed.exhausted&&!bright.exhausted;
    int recovered=0;
    int cap=width<=0?int(ranked.size()):std::min(width,int(ranked.size()));
    for(int j=0;j<cap;++j){
      auto& r=frozen[j];int i=r.move;
      const int through=j==0?expected:follow(a,v.ids[i]);
      const int won=through==real.b.n;
      ++trace.probes;trace.wins+=won;recovered+=won;
      output<<trace.id<<','<<a.used<<','<<pivot-a.used<<','<<q.slot<<','<<q.open<<','<<q.hit<<','<<q.pairs
            <<','<<q.group<<','<<q.locked<<','<<q.loose<<','<<ranked.size()<<','<<j+1<<','<<r.rawRank<<','
            <<ranked[j].prior<<','<<r.rawPrior<<','<<v.ids[i]<<','<<g.type[i]<<','<<r.repeat<<','<<r.unlocked
            <<','<<r.opens<<','<<r.exposes<<','<<r.depth<<','<<g.pile[i]<<','<<int(g.type[pick]==g.type[i])
            <<','<<certain<<','<<best<<','<<r.visibility<<','<<r.confirm<<','<<through<<','<<won<<'\n';
    }
    ++trace.calls;
    trace.saved+=recovered>0;
  }
  void run(const fs::path& destination,const fs::path& decisions,int pivot,int width){
    auto a=start();
    Public view;
    std::ofstream file;
    bool compare=!decisions.empty();
    std::vector<int> expected,chosen;
    if(compare){
      std::ifstream in(decisions/(std::to_string(trace.id)+".taps.csv"));
      std::string line;std::getline(in,line);
      while(std::getline(in,line)){
        for(char& c:line)if(c==',')c=' ';
        std::istringstream one(line);int id,after,step,move,actual;
        one>>id>>after>>step>>move>>actual;
        if(!one||id!=trace.id||after!=int(expected.size())||step!=after+1)throw std::logic_error("stale trace");
        expected.push_back(actual);chosen.push_back(move);
      }
      if(expected.empty()||pivot<0||pivot>=int(expected.size()))throw std::runtime_error("invalid pivot");
      file.open(destination/(std::to_string(trace.id)+".decisions.csv"));
      file<<"case,after,distance,tray,free,hit,pairs,sets,locked,loose,choices,rank,raw,prior,rawp,judge,"
            "symbol,held,exposed,recognized,change,height,pile,same,supported,maximum,graph,bright,steps,win\n"
          <<std::setprecision(10);
    }else{
      file.open(destination/(std::to_string(trace.id)+".taps.csv"));
      file<<"case,after,step,tile,judge\n";
    }
    if(!file)throw std::runtime_error("file");
    const std::set<int> distances{0,1,2,3,5,8,12,18,27,40,60,90,135};
    while(a.used<real.b.n){
      observe(a,view);
      std::vector<Candidate> ranked;
      if(!policy.flow.rank(view.v,view.kinds,policy,ranked)){
        if(view.v.bar.size()!=CAP-1)throw std::logic_error("dead position");
        break;
      }
      const int j=ranked.front().tile,i=view.ids[j];
      if(!view.v.lit[j]||real.b.visible(i,a.s.gone)!=1)throw std::runtime_error("invalid");
      if(!compare)file<<trace.id<<','<<a.used<<','<<a.used+1<<','<<j<<','<<i<<'\n';
      else{
        if(a.used>=int(expected.size())||expected[a.used]!=i||chosen[a.used]!=j)throw std::logic_error("policy changed");
        if(distances.count(pivot-a.used)&&ranked.size()>1)
          alternatives(view,a,pivot,width,int(expected.size()),ranked,file);
      }
      trace.path=trace.path*0x9E3779B97F4A7C15ull+uint64_t(i+1);
      a.tap(i);
    }
    if(compare&&a.used!=int(expected.size()))throw std::logic_error("different continuation");
    trace.win=a.used==real.b.n;trace.steps=a.used;
    if(trace.win&&a.s.bar.size())throw std::logic_error("not empty");
    file.close();if(!file)throw std::runtime_error("log failed");
  }
};
} // namespace field
#ifndef STUDY_TRACE_ONLY
int main(int argc,char** argv){
  using namespace field;
  if(argc!=5&&argc!=7){std::cerr<<"dataset ids_or_pivots destination workers [trace width]\n";return 1;}
  fs::path folder=argv[1],out=argv[3],source;
  int width=0,jobs=std::stoi(argv[4]);
  if(argc==7){source=argv[5];width=std::stoi(argv[6]);}
  std::ifstream file(argv[2]);
  int id,pivot=-1;
  std::vector<std::pair<int,int>> tasks;
  while(file>>id){
    if(argc==7&&!(file>>pivot))throw std::runtime_error("missing pivot");
    tasks.emplace_back(id,pivot);
  }
  if(!file.eof()||tasks.empty()||jobs<1||jobs>32||!fs::create_directories(out))return 3;
  auto policy=std::make_unique<lane::PolicyInput>();policy->load();
  auto& flow=policy->flow;
  if(flow.lens||flow.risk||flow.chain||flow.advice.reader||flow.kind!=1||flow.horizon!=3)
    throw std::runtime_error("expected the simple three-clear single-step policy");
  std::ofstream log(out/"trace.csv");
  log<<"case,n,steps,win,path,positions,recoverable,probes,wins\n";
  int64_t won=0,steps=0,questions=0,probes=0,recovered=0;
  for(int k=0;k<int(tasks.size());k+=32){
    int m=std::min(int(tasks.size())-k,32);
    std::vector<Trace> pending(m);
    share(jobs,m,[&](int j){
      auto [i,at]=tasks[k+j];
      Study game(i,load(folder/(std::to_string(i)+".txt")),*policy);
      game.run(out,source,at,width);
      pending[j]=game.trace;
    });
    for(auto& result:pending){
      auto& t=result;
      log<<t.id<<','<<t.n<<','<<t.steps<<','<<t.win<<','<<t.path<<','<<t.calls<<','<<t.saved<<','
         <<t.probes<<','<<t.wins<<'\n';
      won+=t.win;steps+=t.steps;questions+=t.calls;probes+=t.probes;recovered+=!t.win&&t.saved>0;
    }
    if((k+m)%160==0||k+m==int(tasks.size())){
      log.flush();
      std::cout<<k+m<<" games "<<won<<" won "<<steps<<" steps "<<questions<<" positions "
               <<probes<<" branches "<<recovered<<" repairable"<<std::endl;
    }
  }
  log.close();return log?0:4;
}
#endif
