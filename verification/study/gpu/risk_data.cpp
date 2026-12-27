// Counterfactual supervision for positions without three clearances on
// the recognized graph. This is only a synthetic data generator.
#include "screen.hpp"
#include "observed.hpp"
#include "diverse.hpp"
#include "risk.hpp"
#include <bitset>
#include <fstream>
#include <filesystem>
#include <iostream>
using namespace sheep;
using Judge=lane::Closures<__uint128_t>;
using lane::RiskInputs;
namespace {
struct Decision {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left=0;
};
struct Example {
  int game,used,actions,maximum,best;
};
struct Row {
  int16_t disclosed,actual;
  _Float16 x[RiskInputs::N];
};
static_assert(sizeof(Row)==516);
struct Output {
  std::vector<Example> events;
  std::vector<Row> rows;
  int wins=0,reached=0,active=0,wide=0,cutoff=0,ranked=0,decisions=0,mistakes=0;
};

// Exact upper bound with synthetic training truth. Only this judge has
// colors for unseen cards. No selected move can depend on its outputs.
int judge(const Level& l,const State& s,const std::vector<int>& order,
          const std::vector<int>& ids,const std::vector<int>& legal,int depth,int budget,
          std::vector<int>& labels){
  // Even with all the right symbols, clearing d triples can use at most
  // 7 - occupied + 3*(d-1) clicks before and including the last triple.
  const int maxCost=7-int(s.bar.size())+3*(depth-1);
  Judge q;
  q.limit=budget;q.horizon=depth;q.occupied=int(s.bar.size());
  // Use the original color IDs only inside this synthetic post-hoc judge.
  for(int i=0;i<l.b.n;i++)if(s.gone[i])++q.bar[l.type[i]];
  for(int& t:q.bar)t%=3;
  int index[MAXN];std::fill_n(index,l.b.n,-1);
  for(int i:order)if(!s.gone[i]){
    bool possible=true;
    Judge::Set pre=0;
    for(int j:l.b.above[i])if(!s.gone[j]){
      if(index[j]<0){possible=false;break;}
      pre|=q.closure[index[j]];
    }
    if(!possible||Judge::count(pre)>=maxCost)continue;
    if(q.size==q.Capacity)return 1;
    int j=index[i]=q.size++;
    q.add(j,l.type[i],pre);
  }
  for(int card:legal){
    int j=index[ids[card]];
    if(j<0||q.closure[j]!=q.bit(j))throw std::logic_error("missing action");
    int score=q.first(j);
    if(!score)return 2;
    labels.push_back(score);
  }
  return 0;
}
void study(Output& out,int id,const Level& l,const State& s,const std::vector<int>& order,
           const std::vector<int>& ids,const View& v,int kinds,const lane::PolicyInput& actor,int depth){
  if(v.bar.size()<2||v.pos.size()>64)return;
  ++out.active;
  lane::Skyline graph;
  if(!graph.read(v,kinds))return;
  std::vector<int> legal;
  for(int i=0;i<graph.n;++i)if(v.lit[i]&&(v.bar.size()<6||graph.q.held[v.type[i]]==2))legal.push_back(i);
  if(legal.size()<2||legal.size()>lane::A)return;
  std::vector<lane::Moments> features;
  // The screen() depth is the length of the longest observed path.
  if(!graph.extract(v,legal,features))throw std::logic_error("extract");
  if(actor.model.tactical)for(int i=0;i<int(legal.size());++i)
    lane::prospects(graph.q,graph.option[legal[i]],features[i].proof);
  if(actor.restore)actor.estimator.correct(features,actor.restore,actor.gain);
  const auto logits=lane::Flow::score(actor.model,features);
  RiskInputs inputs;
  if(!inputs.collect(v,graph,legal,features,logits))return;
  ++out.reached;
  std::vector<int> labels;
  int result=judge(l,s,order,ids,legal,depth,4096,labels);
  if(result==1){++out.wide;return;}
  if(result==2){++out.cutoff;return;}
  int lo=99,hi=0;
  for(int j=0;j<int(legal.size());++j){
    auto& row=out.rows.emplace_back();
    row.disclosed=int16_t(inputs.known[j]);row.actual=int16_t(labels[j]);
    for(int k=0;k<RiskInputs::N;k++)row.x[k]=_Float16(inputs.rows[j][k]);
    if(inputs.known[j]/8==inputs.maximum){
      lo=std::min(lo,labels[j]/8);
      hi=std::max(hi,labels[j]/8);
    }
  }
  out.ranked+=lo<hi;
  out.mistakes+=labels[inputs.best]/8<hi;
  out.events.push_back({id,int(v.past.size()),int(legal.size()),inputs.maximum,inputs.best});
}
void game(Output& out,int id,uint64_t seed,const lane::PolicyInput& actor,int depth,int sample){
  Rng r(seed+id),draw(seed+344913+id);
  Level l=practice::diversified(r),shown;shown.b=l.b;
  State s=fresh(l);
  std::vector<int> order(l.b.n);std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](int i,int j){return l.b.pos[i].z>l.b.pos[j].z;});
  Budget b;b.blindMode=true;b.threads=1;b.most=12;
  int names[MAXT],distinct=0;std::fill_n(names,MAXT,-1);
  for(int used=0;used<l.b.n;){
    for(int i=0;i<l.b.n;++i)if(s.type[i]==UNKNOWN&&l.b.visible(i,s.gone)>=SEEN){
      int& t=names[l.type[i]];
      if(t<0)t=distinct++;
      s.type[i]=t;
    }
    shown.type=s.type;
    std::vector<int> ids;
    auto v=screen(shown,s,ids);
    Decision plan;
    const int kinds=std::max(15,distinct);
    if(!actor.flow.choose(v,kinds,b,plan,actor)){
      if(s.bar.size()!=6)throw std::logic_error("no action");
      return;
    }
    ++out.decisions;
    // Lock the behavior before looking up any target.
    const auto line=plan.line;
    if(draw.below(100)<sample)study(out,id,l,s,order,ids,v,kinds,actor,depth);
    for(int j:line){
      int i=ids[j],t=s.type[i],n=int(s.bar.size());
      if(t<0||s.gone[i]||!v.lit[j])throw std::logic_error("impossible training tap");
      s.gone[i]=true;s.bar.push_back(0);
      s.last=insertBar(s.bar.data(),n,t)?-1:i;
      if(n>=7)throw std::logic_error("overflow");
      s.bar.resize(n);++used;
    }
  }
  out.wins=s.bar.empty();
}
}
int main(int argc,char**argv){
  if(argc!=7)return 1;
  std::string prefix=argv[1];
  if(std::filesystem::exists(prefix+".choices")||std::filesystem::exists(prefix+".positions"))return 2;
  int n=std::stoi(argv[2]),workers=std::stoi(argv[4]),depth=std::stoi(argv[5]),sample=std::stoi(argv[6]);
  uint64_t seed=std::stoull(argv[3]);
  if(n<1||workers<1||workers>32||depth<3||depth>6||sample<1||sample>100)return 3;
  auto actor=std::make_unique<lane::PolicyInput>();
  actor->load();
  if(actor->flow.pair||actor->flow.lens)throw std::runtime_error("training expects the base public actor");
  std::ofstream events(prefix+".positions",std::ios::binary),choices(prefix+".choices",std::ios::binary);
  int64_t games=0,total=0,cases=0,options=0,candidates=0,wide=0,cutoff=0,distinct=0,miss=0,win=0;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<n;i+=64){
    int count=std::min(n-i,64);
    std::vector<Output> tmp(count);
    share(workers,count,[&](int j){game(tmp[j],i+j,seed,*actor,depth,sample);});
    for(auto& g:tmp){
      ++games;total+=g.decisions;win+=g.wins;
      cases+=g.events.size();options+=g.rows.size();candidates+=g.reached;
      wide+=g.wide;cutoff+=g.cutoff;distinct+=g.ranked;miss+=g.mistakes;
      events.write(reinterpret_cast<const char*>(g.events.data()),g.events.size()*sizeof(Example));
      choices.write(reinterpret_cast<const char*>(g.rows.data()),g.rows.size()*sizeof(Row));
    }
    if(!choices||!events)return 4;
    if(games==n||games%512==0||games==64){
      choices.flush();events.flush();
      std::cout<<games<<" games, "<<win<<" wins, "<<total<<" decisions, "<<candidates<<" eligible, "
               <<cases<<" states, "<<options<<" options, "<<wide<<" wide, "<<cutoff<<" limit, "
               <<distinct<<" distinguishable, "<<miss<<" regret, "
               <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s"<<std::endl;
    }
  }
  return 0;
}
