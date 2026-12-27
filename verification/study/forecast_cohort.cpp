// Score all predictions only after a full public-policy play. The histogram
// is computed from screen(view) before a click, never from deck labels.
// Subsequent revelations are read only in the judge phase.
#define STUDY_PATH_ONLY
#include "forensics.cpp"
#include "gpu/cohort.hpp"
#include <iomanip>

namespace {
using cohort::Counts;
using cohort::Prediction;
using cohort::Weights;
void verify(bool v){if(!v)throw std::logic_error("cohort replay");}

struct Score {
  double nll=0,brier=0,top=0;
  void observe(const Weights& p,int target){
    double z=0,best=0;
    int tied=0;
    for(int i=0;i<15;++i){
      double q=.98*p[i]+.02/15.;
      best=std::max(best,p[i]);z+=q;
      if(i==target)nll-=std::log(q);
      brier+=(q-(i==target))*(q-(i==target));
    }
    verify(std::abs(z-1)<1e-7);
    for(int i=0;i<15;++i)tied+=best-p[i]<1.e-11;
    if(best-p[target]<1.e-11)top+=1./tied;
  }
};
struct Set {
  int n=0,revealed=0,possible=0,outside=0;
  Score model[4];
  void add(const Prediction& p,bool fit,int type){
    ++revealed;
    if(type>=15){++outside;return;}
    ++n;possible+=fit;
    Weights flat{};
    std::fill_n(flat.begin(),15,1./15.);
    model[0].observe(flat,type);
    model[1].observe(fit?p.base:flat,type);
    model[2].observe(fit?p.clustered:flat,type);
    model[3].observe(fit?p.mixture:flat,type);
  }
};
struct Snapshot{
  int available=-1,observed=-1,unique=-1;
  double evidence=0;
};
constexpr int steps[]={0,24,48,96,144};
std::string one(const Level& l,int id,const Path& path){
  Level publicBoard;publicBoard.b=l.b;
  auto s=fresh(l);
  std::array<int,MAXT> name;name.fill(-1);
  int distinct=0;
  Snapshot log[5];
  Set all,stack;
  int sequence=0;
  auto reveal=[&](const Prediction* p,bool fit,bool pile){
    for(int j=0;j<l.b.n;++j)if(s.type[j]==UNKNOWN&&l.b.visible(j,s.gone)>=SEEN){
      int& t=name[l.type[j]];
      if(t<0)t=distinct++;
      if(p){
        all.add(*p,fit,t);
        if(pile)stack.add(*p,fit,t);
      }
      s.type[j]=t;
    }
  };
  reveal(nullptr,false,false);
  for(const auto& tap:path.moves){
    std::vector<int> ids;
    publicBoard.type=s.type;
    const auto v=screen(publicBoard,s,ids);
    int pick=int(std::find(ids.begin(),ids.end(),tap.pick)-ids.begin());
    verify(pick<int(ids.size())&&v.lit[pick]&&!s.gone[tap.pick]);
    Counts x{};
    int h=0;
    for(const auto& symbols:{&v.type,&v.pastType})for(int t:*symbols){
      verify(t>=0&&t<int(x.size()));++x[t];++h;
    }
    // The same current face cannot be counted again as a past card.
    int recorded=0;
    for(int t:s.type)recorded+=t!=UNKNOWN;
    verify(recorded==h);
    Prediction pred{};
    bool usable=distinct<=15&&pred.fit(x);
    for(int a=0;a<5;++a)if(sequence==steps[a]){
      log[a]={int(usable),h,distinct,usable?std::log(pred.odds):0.};
    }
    // Only now apply the action and identify the new labels for scoring.
    int i=tap.pick,n=int(s.bar.size());
    s.gone[i]=1;s.bar.push_back(0);
    s.last=insertBar(s.bar.data(),n,s.type[i])?-1:i;
    s.bar.resize(n);verify(n<7);
    reveal(&pred,usable,tap.pile>0);
    ++sequence;
  }
  std::ostringstream out;
  out<<std::setprecision(12)<<id<<','<<l.b.n<<','<<sequence<<','<<path.fingerprint;
  for(auto& w:log)out<<','<<w.available<<','<<w.observed<<','<<w.unique<<','<<w.evidence;
  for(auto* src:{&all,&stack}){
    out<<','<<src->n<<','<<src->possible<<','<<src->outside;
    for(const auto& score:src->model)out<<','<<score.nll<<','<<score.brier<<','<<score.top;
  }
  out<<'\n';return out.str();
}
}

int main(int argc,char**argv){
  if(argc!=5||fs::exists(argv[3]))return 1;
  auto policy=std::make_unique<PolicyInput>();policy->load();
  verify(!policy->flow.chain&&!policy->flow.routes.price);
  int jobs=std::stoi(argv[4]);verify(jobs>0&&jobs<=16);
  std::ifstream source(argv[2]);
  std::vector<int> tasks;int i;
  while(source>>i)tasks.push_back(i);
  verify(!tasks.empty()&&source.eof());
  std::vector<std::string> results(tasks.size());
  share(jobs,int(tasks.size()),[&](int k){
    int id=tasks[k];Level l;Pos pos;int t;
    std::ifstream in(fs::path(argv[1])/(std::to_string(id)+".txt"));
    while(in>>pos.x>>pos.y>>pos.z>>t){l.b.pos.push_back(pos);l.type.push_back(t);}
    verify(in.eof()&&!l.type.empty());
    l.b.build();
    auto path=play(l,*policy);
    results[k]=one(l,id,path);
  });
  std::ofstream out(argv[3]);
  out<<"case,n,steps,path";
  for(int step:steps)for(auto name:{"available","observed","unique","evidence"})out<<','<<name<<step;
  for(std::string set:{"all","pile"}){
    out<<','<<set<<"_targets,"<<set<<"_supported,"<<set<<"_outside";
    for(std::string method:{"flat","base","tilt","mix"})
      for(auto metric:{"nll","brier","top"})out<<','<<set<<'_'<<method<<'_'<<metric;
  }
  out<<'\n';
  for(auto& line:results)out<<line;
  out.close();verify(bool(out));
  std::cout<<tasks.size()<<" trajectories"<<std::endl;
}
