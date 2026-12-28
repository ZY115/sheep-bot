// Train the length of a public batch. Every prefix is evaluated, even if
// one of its earlier actions already disagreed with the single-step teacher.
// No observations are made between taps of a forced batch.
#define STUDY_SWEEP_ONLY
#include "duals.cpp"

namespace prefixes {
using namespace switches;
struct Row {
  int game,start,length,size,steps,teacher,joined,divergence,identical;
  _Float16 x[128];
};
static_assert(sizeof(Row)==292);
struct Proposal {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left=0;
};
struct Episode {
  int n=0,steps=0,plans=0,checked=0;
  std::uint64_t signature=0;
  std::vector<Row> rows;
};
struct Batch {
  int start;
  std::vector<int> tiles;
  std::vector<lane::Pause::Row> inputs;
};
struct Run:Experiment {
  using Experiment::Experiment;
  std::pair<int,int> suffix(PlayerState now,bool merge,int& joined){
    Public v;
    while(now.used<real.b.n){
      observe(now,v);
      if(merge&&now.used<int(record.size())&&same(now,record[now.used])){
        joined=now.used;
        now=record.back();break;
      }
      int j=choose(v);
      if(j<0)break;
      int tile=v.ids.at(j);
      if(real.b.visible(tile,now.s.gone)!=1)throw std::logic_error("unavailable suffix tap");
      now.tap(tile);
    }
    if(now.used==real.b.n?!now.s.bar.empty():now.s.bar.size()!=6)
      throw std::logic_error("invalid terminal state");
    return {now.used,now.hits};
  }
  void play(Episode& e,Rng& rng,int id,int rate,bool audit){
    PlayerState now;now.s=fresh(real);now.name.fill(-1);
    std::vector<Batch> frozen;
    Public v;
    Budget b;b.blindMode=true;b.most=6;
    while(true){
      observe(now,v);record.push_back(now);
      if(now.used==real.b.n)break;
      int j=-1;
      if(rng.below(100)<rate){
        Batch q{now.used};Proposal offer;
        if(policy.flow.decide(v.v,v.kinds,b,offer,policy,&q.inputs)){
          if(q.inputs.size()+1!=offer.line.size()||offer.line.front()!=offer.c.front().tile||
             offer.line.size()>6)throw std::logic_error("unstable offer");
          j=offer.line[0];
          for(int index:offer.line){
            if(!v.v.lit.at(index))throw std::logic_error("not an originally visible target");
            q.tiles.push_back(v.ids.at(index));
          }
          if(q.tiles.size()>1)frozen.push_back(std::move(q));
        }
        if(audit&&j!=choose(v))throw std::logic_error("teacher choice changed");
      }else j=choose(v);
      if(j<0){
        if(now.s.bar.size()!=6)throw std::logic_error("non-terminal teacher");
        break;
      }
      int tile=v.ids.at(j);
      if(real.b.visible(tile,now.s.gone)!=1)throw std::logic_error("teacher blocked");
      e.signature=e.signature*0x9e3779b97f4a7c15ull+std::uint64_t(tile+1);
      behavior.push_back(tile);now.tap(tile);
    }
    e.n=real.b.n;e.steps=now.used;e.plans=int(frozen.size());
    if(e.steps==e.n&&!now.s.bar.empty())throw std::logic_error("uncleared tray");
    // No decision below can affect the inputs or teacher path above.
    for(const auto& q:frozen){
      PlayerState s=record.at(q.start);
      int disagreement=0;
      for(int k=0;k<int(q.tiles.size());++k){
        int tile=q.tiles[k];
        if(!disagreement&&(s.used==e.steps||tile!=behavior.at(s.used)))disagreement=k+1;
        if(real.b.visible(tile,s.s.gone)!=1)throw std::logic_error("batch blocked");
        s.tap(tile);
        if(k==0){
          if(disagreement)throw std::logic_error("first item not shared");
          continue;
        }
        int joined=-1;
        auto [steps,hits]=suffix(s,true,joined);
        if(joined>=0&&(steps!=e.steps||joined<s.used))throw std::logic_error("false meeting");
        // Even if physical tap order is identical, delaying symbol numbering
        // until the next observation can produce a different public name map.
        int identical=joined==s.used||(s.used==e.n&&steps==e.steps);
        Row out{id,q.start,k+1,e.n,steps,e.steps,joined,disagreement,identical};
        for(int col=0;col<128;++col)out.x[col]=q.inputs.at(k-1)[col];
        e.rows.push_back(out);
        if(audit){
          PlayerState plain=record.at(q.start);
          for(int m=0;m<=k;++m)plain.tap(q.tiles[m]);
          int ignored=-1;
          auto check=suffix(plain,false,ignored);
          if(check.first!=steps||check.second!=hits||ignored!=-1)
            throw std::logic_error("unmerged simulation differs");
          ++e.checked;
        }
      }
    }
  }
};
} // namespace prefixes

int main(int argc,char** argv){
  using namespace prefixes;
  if(argc!=7){std::cerr<<"dest count seed jobs rate verify_grids\n";return 1;}
  fs::path dst=argv[1];
  int count=std::stoi(argv[2]),jobs=std::stoi(argv[4]),rate=std::stoi(argv[5]),audit=std::stoi(argv[6]);
  auto seed=std::stoull(argv[3]);
  if(count<=0||jobs<1||jobs>32||rate<0||rate>100||audit<0||audit>count)return 2;
  auto p=std::make_unique<lane::PolicyInput>();p->load();
  auto& f=p->flow;
  if(f.horizon||f.pressure||!f.pair||!f.correctAll||f.trio||f.capacityMode!=1||!p->model.capacity||
     f.settle.rule!=14||f.ratio!=.5||f.merger||p->restore!=1||f.chain||f.messages||f.pace||
     f.router||f.draw.mode||f.future.depth||f.protectOrder.period||f.review.rule||f.tight.criterion||
     f.pause.net||f.sense||f.burst||f.margin||f.ordering||f.reserve.horizon||f.lens||f.orientation)
      throw std::runtime_error("requires the frozen public two-network player");
  if(rate){f.chain=3;f.span=6;}
  if(!fs::create_directories(dst))return 3;
  std::ofstream meta(dst/"params.json"),summary(dst/"cases.csv"),data(dst/"records",std::ios::binary);
  meta<<"{\"seed\":"<<seed<<",\"count\":"<<count<<",\"jobs\":"<<jobs
      <<",\"audit\":"<<audit<<",\"rate\":"<<rate<<"}\n";meta.close();
  summary<<"case,n,steps,win,path,plans,rows,checked,disagreements,immediate,joined,gain,loss\n";
  long long rows=0,won=0,checked=0,up=0,down=0,plans=0;
  for(int start=0;start<count;start+=32){
    int n=std::min(count-start,32);
    std::vector<Episode> answers(n);
    share(jobs,n,[&](int j){
      int id=start+j;
      Rng design(seed+id),draw((seed+id)^0x106689d45497fdb5ull);
      Run run(*p,design);run.play(answers[j],draw,id,rate,id<audit);
    });
    for(int j=0;j<n;++j){
      const auto& e=answers[j];
      int different=0,immediate=0,joined=0,gain=0,loss=0;
      for(auto& r:e.rows){
        different+=r.divergence>0;immediate+=r.identical;joined+=r.joined>=0;
        gain+=r.steps==r.size&&r.teacher<r.size;
        loss+=r.teacher==r.size&&r.steps<r.size;
      }
      if(!e.rows.empty())data.write(reinterpret_cast<const char*>(e.rows.data()),e.rows.size()*sizeof(prefixes::Row));
      summary<<start+j<<','<<e.n<<','<<e.steps<<','<<(e.steps==e.n)<<','<<e.signature<<','
             <<e.plans<<','<<e.rows.size()<<','<<e.checked<<','<<different<<','<<immediate<<','
             <<joined<<','<<gain<<','<<loss<<'\n';
      won+=e.steps==e.n;rows+=e.rows.size();checked+=e.checked;plans+=e.plans;up+=gain;down+=loss;
    }
    if(!start||(start+n)%128==0||start+n==count){
      summary.flush();data.flush();
      if(!summary||!data||!meta)throw std::runtime_error("prefix data write");
      std::cout<<start+n<<" games "<<won<<" won "<<plans<<" plans "<<rows<<" prefixes "
               <<checked<<" checked "<<up<<" gained "<<down<<" lost"<<std::endl;
    }
  }
  summary.close();data.close();return summary&&data?0:5;
}
