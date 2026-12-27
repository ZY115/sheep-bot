// Pure CPU policy for a public View. This module has no access to the
// simulator, case id, sampled hidden cards, or the training environment.
#pragma once
#include "skyline.hpp"
#include "height.hpp"
#include <stdexcept>
#include <numeric>
namespace lane {
struct Flow {
  Player other{},third{};
  bool pair=false,trio=false;
  int merger=0;   // 0: log odds, 1: probability mixture, 2: clipped log odds
  int veto=0,begin=4;
  int chain=0,span=1,margin=0,stop=6;
  double ratio=1.,weight=1.;
  void configure(){
    auto specified=[](const char* name){auto p=std::getenv(name);return p&&*p?p:nullptr;};
    auto option=[&](const char* name,int base){auto p=specified(name);return p?std::stoi(p):base;};
    if(auto path=specified("STUDY_OTHER")){
      if(!other.load(path))throw std::runtime_error("invalid second model");
      pair=true;
    }
    if(auto path=specified("STUDY_THIRD")){
      if(!pair||!third.load(path))throw std::runtime_error("invalid third model");
      trio=true;
    }
    merger=option("STUDY_MERGE",0);ratio=option("STUDY_RATIO",100)*.01;
    weight=option("STUDY_THIRD_WEIGHT",100)*.01;
    veto=option("STUDY_VETO",0);begin=option("STUDY_BEGIN",4);
    chain=option("STUDY_CHAIN",0);span=option("STUDY_SPAN",4);
    margin=option("STUDY_MARGIN",0);stop=option("STUDY_STOP",6);
    if(merger<0||merger>2||ratio<=0||weight<=0||begin<0||begin>6||veto<0||veto>3||
       chain<0||chain>5||span<1||span>12||margin<0||margin>100||stop<1||stop>6)
      throw std::runtime_error("invalid flow configuration");
  }

  // A certificate that after selecting i some triple can still be taken
  // from the CURRENTLY bright set. It need not be the very next move.
  static bool exit(const Stats& q,int t){
    if(q.held[t]==2)return true;
    const int space=CAP-q.slot-1;
    for(int u=0;u<q.types;++u){
      const int need=3-q.held[u]-(u==t);
      if(need<=space&&q.free[u]-(u==t)>=need)return true;
    }
    return false;
  }
  static std::vector<float> score(const Player& model,const std::vector<Moments>& rows){
    int n=int(rows.size());
    std::vector<float> result(n),local(model.context?64*n:0);
    float pool[128]={};
    for(int i=0;i<n;++i){
      const auto* x=rows[i].sum;const auto* z=model.publicInputs?x+Whole:nullptr;
      result[i]=model.context?model.evaluate(x,pool,local.data()+64*i,z):model.evaluate(x,nullptr,nullptr,z);
    }
    model.rescore(pool,local.data(),result.data(),n);
    return result;
  }
  static void scale(std::vector<float>& logits,double temp,int merge){
    const float top=*std::max_element(logits.begin(),logits.end());
    double total=0;
    for(auto& f:logits){
      f=float((f-top)/temp);
      if(merge==2)f=std::max(-4.f,f);
      if(merge==1)total+=(f=std::exp(f));
    }
    if(merge==1)for(auto& f:logits)f=float(f/total);
  }

  template<class Params>
  bool rank(const View& v,int kinds,const Params& cfg,std::vector<Candidate>& result)const{
    Skyline graph;
    if(!graph.read(v,kinds))return false;
    const auto& q=graph.q;
    std::vector<int> legal;
    for(int i=0;i<graph.n;++i)if(v.lit[i]&&
        (q.held[v.type[i]]==2||(q.slot<CAP-1&&(cfg.relaxed||!q.hit))))legal.push_back(i);
    if(legal.empty())return false;
    if(legal.size()==1){result.push_back({legal.front(),1});return true;}
    std::vector<Moments> rows;
    // The client uses group markers (1000 for bright cards and 3000-level
    // for history). Only the partial order is meaningful. In particular
    // raw signed z and differences of raw z are not measured depths.
    View projection=v;
    for(int i=0;i<graph.n;++i)projection.pos[i].z=-graph.depth[i];
    for(int i=graph.n;i<graph.m;++i)projection.past[i-graph.n].z=-graph.depth[i];
    if(!graph.extract(projection,legal,rows))return false;
    std::vector<float> secondary,tertiary;
    // A calibrated policy can use corrected depth features while policies
    // trained directly on observations consume the original, unmodified rows.
    if(pair)secondary=score(other,rows);
    if(trio)tertiary=score(third,rows);
    if(cfg.restore)cfg.estimator.correct(rows,cfg.restore,cfg.gain);
    auto first=score(cfg.model,rows);
    if(pair){
      scale(first,cfg.temperature,merger);scale(secondary,cfg.temperature,merger);
      if(trio)scale(tertiary,cfg.temperature,merger);
      for(size_t k=0;k<first.size();++k){
        first[k]=float((first[k]+ratio*secondary[k]+(trio?weight*tertiary[k]:0.))/
                       (1.+ratio+(trio?weight:0.)));
      }
    }
    std::vector<int> order(legal.size());std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return first[i]>first[j];});
    double total=0;
    for(int k:order){
      double prior=pair&&merger==1?double(first[k]):
                     std::exp((first[k]-first[order.front()])/(pair?1.:cfg.temperature));
      result.push_back({legal[k],float(prior)});total+=prior;
    }
    for(auto& c:result)c.prior=float(c.prior/total);
    if(veto&&q.slot>=begin){
      auto safe=[&](const Candidate& c){
        int t=v.type[c.tile];
        if(exit(q,t))return true;
        if(veto==1)return false;
        // A reveal has option value. Permit it if a newly lit dim card
        // would give a way out, or if we cannot certify its contents.
        const auto& a=graph.option[c.tile];
        Stats after=q;
        for(int k=0;k<a.n;k++)if(a.blockers[k]==1){
          if(!a.visible[k]||veto==3)return true;
          ++after.free[a.label[k]];
        }
        return exit(after,t);
      };
      if(!safe(result.front())){
        auto choice=std::find_if(result.begin()+1,result.end(),safe);
        if(choice!=result.end())std::rotate(result.begin(),choice,choice+1);
      }
    }
    return true;
  }

  // For any subset in any order, the number of letters t left over is
  // (initial[t]+accepted[t])%3. Its maximum is min(2,initial[t]+planned[t]).
  // This checks even missed taps, on the assumption of no duplicate taps.
  static bool robust(const View& v,const std::vector<int>& line,int add){
    int counts[K]={},worst=0;
    for(int t:v.bar)++counts[t];
    for(int i:line)++counts[v.type[i]];
    ++counts[v.type[add]];
    for(int n:counts)worst+=std::min(n,2);
    return worst<CAP;
  }

  // Project one public turn. We never rely on the identity of newly exposed
  // cards. An originally dim card can stop the sequence, never join it.
  bool advance(View& v,int i)const{
    if(chain<4&&v.pile[i]>0)return false;
    const auto picked=v.pos[i];
    const int t=v.type[i];
    if(chain==1){
      if(v.pile[i]!=-1){
        for(auto f:v.fog)if(std::abs(f[0]+2-picked.x-4)<8&&std::abs(f[1]+2-picked.y-4)<8)return false;
        for(int j=0;j<int(v.pos.size());++j)
          if(!v.lit[j]&&Board::overlap(picked,v.pos[j]))return false;
      }
    }
    int n=int(v.bar.size());v.bar.push_back(0);
    bool hit=insertBar(v.bar.data(),n,t);v.bar.resize(n);
    if(n>=CAP||n>stop)return false;
    if(hit)v.cleared[t]+=3;
    v.past.push_back(picked);v.pastType.push_back(t);
    v.pos.erase(v.pos.begin()+i);v.type.erase(v.type.begin()+i);
    v.lit.erase(v.lit.begin()+i);v.pile.erase(v.pile.begin()+i);
    for(int j=0;j<int(v.pos.size());++j)if(!v.lit[j]&&picked.z>v.pos[j].z&&Board::overlap(picked,v.pos[j])){
      bool blocked=false;
      for(auto s:v.pos)if(s.z>v.pos[j].z&&Board::overlap(s,v.pos[j])){blocked=true;break;}
      if(!blocked){
        if(chain<=2)return false;
        v.lit[j]=1;
      }
    }
    return !v.pos.empty();
  }

  template<class Params,class Result>
  bool choose(const View& original,int kinds,const Budget& bud,Result& result,const Params& cfg)const{
    if(!cfg.quick||!bud.blindMode||bud.afterItem||original.mixed||original.moves||original.shuffles||
       original.undos||original.held>=0||int(original.past.size())>=cfg.quick||
       std::any_of(original.out.begin(),original.out.end(),[](int n){return n!=0;}))return false;
    if(!rank(original,kinds,cfg,result.c))return false;
    result.left=std::max(int(original.pos.size()),240-int(original.past.size()));
    int chosen=result.c.front().tile;
    result.line={chosen};
    if(!chain||bud.most<2||span<2)return true;
    View v=original;
    std::vector<int> id(v.pos.size());std::iota(id.begin(),id.end(),0);
    const int limit=std::min(span,bud.most);
    while(int(result.line.size())<limit){
      if(!advance(v,chosen))break;
      id.erase(id.begin()+chosen);
      std::vector<Candidate> next;
      if(!rank(v,kinds,cfg,next))break;
      chosen=next.front().tile;
      int j=id[chosen];
      if(!original.lit[j]||!robust(original,result.line,j))break;
      if(next.size()>1&&next[0].prior-next[1].prior<margin*.01f)break;
      if(chain==5&&original.type[j]!=original.type[result.line.back()])break;
      result.line.push_back(j);
    }
    return true;
  }
};
} // namespace lane
