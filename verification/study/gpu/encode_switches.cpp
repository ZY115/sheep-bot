// Project matched synthetic action sets to the same public representation
// used in C++. Clock, outcomes, physical card IDs and game number all stay
// in separate bookkeeping. Replay every teacher action and verify its hash.
#define STUDY_SWEEP_ONLY
#include "duals.cpp"
#include "exits.hpp"
#include <sstream>

namespace switches {
using Features=lane::BranchFeatures;
using Encoded=std::array<_Float16,Features::Dim*WIDTH>;
static_assert(lane::Features==192&&lane::ProofFeatures==32&&sizeof(Encoded)==3200);

struct Roll {
  int id,n,win,steps,observations,branches,merged,mixed,flipped;
  uint64_t code;
  std::vector<Site> labels;
  std::vector<Encoded> features;
  int ignored=0;
  bool read(std::ifstream& table,std::ifstream& data,int game){
    std::string line;
    if(!std::getline(table,line))return false;
    std::replace(line.begin(),line.end(),',',' ');
    std::istringstream f(line);
    f>>id>>n>>win>>steps>>code>>observations>>branches>>merged>>mixed>>flipped;
    if(!f||id!=game||n<steps||steps<1||int(n==steps)!=win||observations>steps||observations<0)
      throw std::runtime_error("bad record");
    labels.resize(observations);features.resize(observations);
    if(observations&&!data.read(reinterpret_cast<char*>(labels.data()),observations*sizeof(Site)))
      throw std::runtime_error("truncated");
    return true;
  }
};

struct Replay:World {
  using World::World;
  void vectorize(const Public& x,const PlayerState& s,const Site& meta,
                 const std::vector<Candidate>& ranked,Encoded& sample,int& dropped){
    // The metadata controls only which rows are retained. No outcome fields
    // can affect observation construction, ordering or numeric values.
    auto& v=x.v;
    if(meta.after!=s.used||meta.tray!=int(v.bar.size())||meta.faces!=int(v.pos.size())||
       meta.options!=int(ranked.size())||meta.got!=s.hits||meta.count!=std::min(WIDTH,meta.options)||
       meta.symbol!=v.type[ranked[0].tile])throw std::logic_error("changed observation");
    std::vector<int> ranks;
    for(int h=0;h<meta.count;++h){
      const auto& a=meta.moves[h];
      if((h<WIDTH-1&&a.rank!=h)||a.rank<h||a.rank>=int(ranked.size())||
         ranked[a.rank].tile!=a.publicIndex||a.judge!=x.ids.at(a.publicIndex))
        throw std::logic_error("changed contender");
      ranks.push_back(a.rank);
    }
    lane::Skyline g;
    if(!g.read(v,x.kinds))throw std::logic_error("graph");
    std::vector<int> legal;
    for(int i=0;i<g.n;++i)if(v.lit[i]&&(g.q.slot<6||g.q.held[v.type[i]]==2))legal.push_back(i);
    auto observed=v;
    for(int i=0;i<g.n;++i)observed.pos[i].z=-g.depth[i];
    for(int i=g.n;i<g.m;++i)observed.past[i-g.n].z=-g.depth[i];
    std::vector<lane::Moments> normalized;
    if(!g.extract(observed,legal,normalized))throw std::logic_error("features");
    if(policy.restore)policy.estimator.correct(normalized,policy.restore,policy.gain);
    sample.fill(0);
    Features::Records part;
    if(!Features::make(v,g,legal,normalized,ranked,ranks,part)){
      if(g.n<=64&&legal.size()<=64)throw std::logic_error("unexpected missing view");
      ++dropped;return;
    }
    if(meta.game<64&&ranks.size()>=3){
      Features::Records check;
      for(int j=1;j<int(ranks.size());++j)
        if(!Features::make(v,g,legal,normalized,ranked,{0,ranks[j]},check)||
           check[0]!=part[0]||check[1]!=part[j])throw std::logic_error("dependence on sampling");
    }
    for(int j=0;j<meta.count;++j)for(int k=0;k<Features::Dim;++k){
      float a=part[j][k];
      if(!(std::abs(a)<32000.f))throw std::logic_error("invalid feature");
      sample[j*Features::Dim+k]=_Float16(a);
    }
  }
  void process(Roll& batch){
    PlayerState s;
    s.s=fresh(real);s.name.fill(-1);
    Public view;
    int count=0,alternatives=0,mixed=0,merged=0;
    uint64_t code=0;
    if(batch.n!=real.b.n)throw std::logic_error("wrong layout size");
    while(s.used<real.b.n){
      observe(s,view);
      std::vector<Candidate> rank;
      if(!policy.flow.rank(view.v,view.kinds,policy,rank)){
        if(s.s.bar.size()!=CAP-1)throw std::logic_error("unexpected end");
        break;
      }
      if(count<batch.observations&&s.used==batch.labels[count].after){
        auto& row=batch.labels[count];
        if(row.game!=batch.id||row.moves[0].steps!=batch.steps)throw std::logic_error("target");
        bool different=false;
        for(int j=0;j<row.count;++j){
          auto& a=row.moves[j];
          if(a.steps<=row.after||a.steps>batch.n||(a.steps==batch.n?
             a.steps!=3*a.hits:a.steps!=3*a.hits+6))throw std::logic_error("terminal");
          if(a.join>=0){
            if(a.join<=row.after||a.join>a.steps||a.steps!=batch.steps)throw std::logic_error("merge");
            ++merged;
          }
          different|=int(a.steps==batch.n)!=batch.win;
        }
        mixed+=different;alternatives+=row.count-1;
        vectorize(view,s,row,rank,batch.features[count],batch.ignored);
        ++count;
      }
      int i=view.ids[rank[0].tile];
      code=code*0x9e3779b97f4a7c15ull+uint64_t(i+1);s.tap(i);
    }
    if(s.used!=batch.steps||code!=batch.code||count!=batch.observations||merged!=batch.merged||
       mixed!=batch.mixed||alternatives!=batch.branches||int(mixed>0)!=batch.flipped)
      throw std::logic_error("changed episode");
  }
};
} // namespace switches

int main(int argc,char** argv){
  using namespace switches;
  if(argc!=7){std::cerr<<"source destination seed first count jobs\n";return 2;}
  fs::path src=argv[1],out=argv[2];
  int first=std::stoi(argv[4]),n=std::stoi(argv[5]),jobs=std::stoi(argv[6]);
  auto seed=std::stoull(argv[3]);
  if(n<1||first<0||jobs<1||jobs>32||fs::exists(out))return 3;
  std::ifstream table(src/"cases.csv"),labels(src/"sites",std::ios::binary);
  std::string header;
  if(!std::getline(table,header))return 4;
  int offset=0;
  for(int j=0;j<first;++j){
    Roll skip;
    if(!skip.read(table,labels,j))return 4;
    offset+=skip.observations;
  }
  auto pol=std::make_unique<lane::PolicyInput>();pol->load();
  if(pol->flow.alternative.model||pol->flow.capacityMode||pol->model.capacity)
    throw std::logic_error("use the original three-clear teacher");
  std::ofstream dest(out,std::ios::binary);
  int count=0,failed=0;
  for(int start=first;start<first+n;start+=64){
    int m=std::min(first+n-start,64);
    std::vector<Roll> batch(m);
    for(int k=0;k<m;++k)if(!batch[k].read(table,labels,start+k))return 5;
    share(jobs,m,[&](int k){
      Rng r(seed+start+k);
      Replay actor(*pol,r);
      actor.process(batch[k]);
    });
    for(auto& item:batch){
      if(item.observations)
        dest.write(reinterpret_cast<const char*>(item.features.data()),item.observations*sizeof(Encoded));
      failed+=item.ignored;count+=item.observations;
    }
    if(start==first||(start+m-first)%1024==0||start+m==first+n){
      dest.flush();
      if(!dest)throw std::runtime_error("writing");
      std::cout<<start+m-first<<" games from "<<first<<" offset "<<offset<<" positions "<<count
               <<" skipped "<<failed<<std::endl;
    }
  }
  dest.close();
  return dest?0:6;
}
