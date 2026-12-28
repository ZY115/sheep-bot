// Supervise whether a speculative second (or later) tap ought to wait for
// another observation. Synthetic training games only. The teaching player
// receives exactly the same View as the speculative client.
#define STUDY_SWEEP_ONLY
#include "duals.cpp"
namespace stopping {
using namespace switches;
struct Record {
  int game,at,depth,alternative,anchor,joined,left,win,other;
  _Float16 x[128];
};
static_assert(sizeof(Record)==292);

struct Episode {
  int win=0,steps=0,n=0,changed=0,gain=0,cost=0,rejoined=0;
  std::uint64_t path=0;
  std::vector<Record> rows;
};
struct Proposal {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left=0;
};
struct Collect:Experiment {
  using Experiment::Experiment;
  void run(int id,Episode& out,Rng& rng,int rate,bool verify){
    struct Route {
      int at;
      std::vector<int> alternatives;
      std::vector<lane::Pause::Row> rows;
    };
    std::vector<Route> proposals;
    PlayerState current;
    current.s=fresh(real);
    current.name.fill(-1);
    Public view;
    Budget b;b.blindMode=true;b.most=6;
    for(;;){
      observe(current,view);record.push_back(current);
      if(current.used==real.b.n)break;
      int chosen=-1;
      if(rng.below(100)<rate){
        Proposal r;Route q{current.used};
        if(policy.flow.decide(view.v,view.kinds,b,r,policy,&q.rows)){
          if(q.rows.size()+1!=r.line.size())throw std::logic_error("plan alignment");
          chosen=r.c.front().tile;
          if(chosen!=r.line.front())throw std::logic_error("first action displaced");
          if(verify&&chosen!=choose(view))throw std::logic_error("teacher changed");
          if(!q.rows.empty()){
            for(int j=1;j<int(r.line.size());++j)q.alternatives.push_back(view.ids[r.line[j]]);
            proposals.push_back(std::move(q));
          }
        }
      }else chosen=choose(view);
      if(chosen<0){
        if(current.s.bar.size()!=6)throw std::logic_error("end before tray");
        break;
      }
      int i=view.ids[chosen];
      if(real.b.visible(i,current.s.gone)!=1)throw std::logic_error("occluded teacher tap");
      out.path=out.path*0x9e3779b97f4a7c15ull+unsigned(i+1);
      behavior.push_back(i);current.tap(i);
    }
    out.n=real.b.n;out.steps=current.used;out.win=out.steps==out.n;
    // Label a projected route only until its first disagreement with
    // full re-observation. Both actions are then legal on exactly one state.
    for(const auto& q:proposals)for(int j=0;j<int(q.rows.size());++j){
      const int at=q.at+j+1;
      if(at>=out.steps)throw std::logic_error("projected past end");
      const int opinion=q.alternatives[j],teacher=behavior.at(at);
      auto& r=out.rows.emplace_back(Record{id,at,j+1,opinion,teacher,at+1,out.n-at,out.win,out.win});
      for(int k=0;k<128;++k)r.x[k]=q.rows[j][k];
      if(opinion!=teacher){
        switches::Site root{};root.after=at;
        Move forced{};forced.judge=opinion;
        contender(root,forced,true);
        if(verify){
          Move check=forced;check.join=-1;
          contender(root,check,false);
          if(check.steps!=forced.steps||check.hits!=forced.hits)
            throw std::logic_error("rejoin assumption");
        }
        r.joined=forced.join;
        r.other=forced.steps==out.n;
        if(r.other!=r.win&&r.joined>0)throw std::logic_error("false join");
        ++out.changed;
        out.rejoined+=r.joined>0;
        out.gain+=r.other&&!r.win;out.cost+=!r.other&&r.win;
        break;
      }
    }
  }
};
} // namespace stopping

int main(int argc,char** argv){
  using namespace stopping;
  if(argc!=7){std::cerr<<"out games seed jobs rate verify\n";return 1;}
  fs::path dst=argv[1];
  int n=std::stoi(argv[2]),jobs=std::stoi(argv[4]),rate=std::stoi(argv[5]),verify=std::stoi(argv[6]);
  uint64_t base=std::stoull(argv[3]);
  if(n<=0||jobs<1||jobs>32||rate<0||rate>100||verify<0||verify>1)return 2;
  auto p=std::make_unique<lane::PolicyInput>();p->load();
  auto& f=p->flow;
  const bool early=f.horizon==3&&f.pressure==3&&f.kind==1&&f.effort==256&&f.bonus==30&&
                   !f.pair&&!f.capacityMode&&!p->model.capacity;
  const bool late=!f.horizon&&f.pressure==0&&f.pair&&f.correctAll&&!f.trio&&
                  f.capacityMode==1&&p->model.capacity&&f.settle.rule==14&&
                  f.ratio==.5&&f.merger==0&&p->restore==1;
  if((!early&&!late)||f.lens||f.risk||f.advice.reader||f.chain||f.messages||f.pace||f.veto||
     f.pause.net||f.sense||f.burst||f.margin||f.ordering||f.alternative.model||
     f.tight.criterion||f.protectOrder.period||f.reserve.horizon||f.draw.mode||
     f.router||f.review.rule||f.orientation)
    throw std::runtime_error("unsupported teacher");
  // A zero sampling rate takes a teacher-only pass. Compare its game
  // digests with the run that also makes independent, speculative plans.
  if(rate){f.chain=3;f.span=6;}
  if(!fs::create_directories(dst))return 3;
  std::ofstream stamp(dst/"params.json"),data(dst/"records",std::ios::binary),grid(dst/"cases.csv");
  stamp<<"{\"games\":"<<n<<",\"seed\":"<<base<<",\"rate\":"<<rate<<",\"verify\":"<<verify
       <<",\"jobs\":"<<jobs<<"}\n";
  stamp.close();
  grid<<"case,n,steps,win,path,rows,changed,rejoined,gain,cost\n";
  int64_t count=0,changed=0,rejoined=0,gain=0,cost=0,wins=0;
  for(int i=0;i<n;i+=32){
    int m=std::min(32,n-i);
    std::vector<Episode> pending(m);
    share(jobs,m,[&](int j){
      int k=i+j;
      Rng layout(base+k),rng((base+k)^0x5c9c10c5494f8b5full);
      Collect c(*p,layout);
      c.run(k,pending[j],rng,rate,verify!=0);
    });
    for(int j=0;j<m;++j){
      const auto& a=pending[j];
      if(!a.rows.empty())data.write(reinterpret_cast<const char*>(a.rows.data()),a.rows.size()*sizeof(Record));
      grid<<i+j<<','<<a.n<<','<<a.steps<<','<<a.win<<','<<a.path<<','<<a.rows.size()<<','
          <<a.changed<<','<<a.rejoined<<','<<a.gain<<','<<a.cost<<'\n';
      wins+=a.win;count+=a.rows.size();changed+=a.changed;rejoined+=a.rejoined;
      gain+=a.gain;cost+=a.cost;
    }
    if(i==0||(i+m)%256==0||i+m==n){
      grid.flush();data.flush();
      if(!grid||!data)throw std::runtime_error("incomplete pause data");
      std::cout<<i+m<<" deals "<<wins<<" wins "<<count<<" offers "<<changed<<" conflicts "<<rejoined
               <<" rejoined "<<gain<<" positive "<<cost<<" negative"<<std::endl;
    }
  }
  grid.close();data.close();return stamp&&grid&&data?0:5;
}
