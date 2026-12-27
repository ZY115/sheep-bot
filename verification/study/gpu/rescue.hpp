// A marginal calculation for one more revealed, freely playable symbol.
// No simulation, stage identifiers or hidden labels enter this module.
#pragma once
#include <frontier.hpp>
#include "frontier.hpp"
#include "symbol_net.hpp"
#include <map>
#include <memory>
#include <tuple>
namespace anticipate {
using namespace sheep;
using F=lane::Frontier;
struct Gain {
  int baseline=0;
  std::array<double,MAXT> extra{};
  // Precompute closure sets once, reuse the same graph for each possible
  // symbol. No cache value survives a change to the hypothetical tile.
  static bool calculate(const F& layout,int i,int known,int score,int limit,Gain& gain){
    if(layout.size>=F::Capacity||known<1||known>lane::K||!score)return false;
    gain.baseline=score/8;
    for(int t=0;t<known;++t){
      if(layout.bar[t]+F::count(layout.color[t])<2)continue;
      F board=layout;
      board.limit=limit;board.exhausted=false;
      for(auto& e:board.cache)e={};
      int extra=board.size++;
      board.add(extra,t,F::bit(i));
      int after=board.first(i);
      if(!after)return false;
      if(after<score)throw std::logic_error("a free option hurt the optimum");
      gain.extra[t]=after/8-gain.baseline;
    }
    return true;
  }
  double chance(const P& p)const{
    double sum=0;
    for(int t=0;t<MAXT;++t)sum+=p[t]*std::min(1.,extra[t]);
    return sum;
  }
};

// Histories are local to one thread playing one game to completion.
// Require a matching incremental transcript before incorporating feedback.
// The observer sees new PUBLIC faces in the current order. It cannot learn
// from a failed input, simulated chain, hypothetical action or held-out id.
struct Diary {
  using Tile=std::tuple<int,int,int>;
  using Inventory=std::map<Tile,int>;
  Belief prior;
  Forecast pending;
  int expected=-1;
  Inventory onTable,history;
  std::array<int,MAXT> labels{};
  static Tile tile(const Pos& p,int t){return {p.x,p.y,t};}
  static Inventory past(const View& v){
    Inventory q;
    for(size_t j=0;j<v.past.size();++j)++q[tile(v.past[j],v.pastType[j])];
    return q;
  }
  void read(const View& v,bool learn){
    bool valid=learn&&expected>0&&int(v.past.size())==expected&&past(v)==history;
    if(valid){
      auto left=onTable;
      for(size_t j=0;j<v.type.size();++j){
        int t=v.type[j];
        auto key=tile(v.pos[j],t);
        auto it=left.find(key);
        if(it!=left.end()){
          if(!--it->second)left.erase(it);
        }else prior.learn(pending,labels[t]);
      }
      valid=left.empty();
    }
    if(!valid)prior=Belief{};
    expected=-1;
  }
  void commit(const View& v,int i,const Forecast& f,const std::array<int,MAXT>& name){
    pending=f;
    labels=name;
    for(int& t:labels)if(t<0)t=f.known;
    expected=int(v.past.size())+1;
    history=past(v);
    ++history[tile(v.pos[i],v.type[i])];
    onTable.clear();
    for(int j=0;j<int(v.type.size());++j)if(j!=i)++onTable[tile(v.pos[j],v.type[j])];
  }
};
inline thread_local Diary notebook;

struct Adviser {
  std::shared_ptr<SymbolNet> reader;
  int mode=0,pressure=3,limit=1536,turn=1;
  double gain=0,dim=0;
  template<class Options,class File>
  void load(const Options& option,const File& file){
    auto path=file("STUDY_READER");
    if(!path)return;
    reader=std::make_shared<SymbolNet>();
    mode=option("STUDY_AIM",3);
    pressure=option("STUDY_NEED",3);
    limit=option("STUDY_EXTRA",1536);
    turn=option("STUDY_DIARY",1);
    gain=option("STUDY_BELIEVE",1000)*.01;
    dim=option("STUDY_UNLIT",0)*.01;
    if(!reader->load(path)||mode<1||mode>6||turn<0||turn>1||pressure<0||pressure>5||
       limit<1||limit>100000||gain<0||gain>10000||dim<0||dim>1)throw std::runtime_error("invalid forecast settings");
  }
  // A single fresh tile, followed by known actions only. A lit bonus can
  // always be deferred. Its unknown descendants are deliberately ignored.
  bool adjust(const View& original,int kinds,std::vector<Candidate>& options)const{
    if(!reader||options.empty())return false;
    View v=original;
    int known=0;
    std::array<int,MAXT> name;name.fill(-1);
    for(int t:v.type)if(t<0||t>=kinds||t>=lane::K)return false;else name[t]=1;
    for(int t:v.pastType)if(t<0||t>=kinds||t>=lane::K)return false;else name[t]=1;
    for(int& t:name)if(t>0)t=known++;
    if(!known||known>=MAXT)return false;
    for(int& t:v.type)t=name[t];
    for(int& t:v.pastType)t=name[t];
    for(int& t:v.bar){
      if(t<0||t>=kinds||t>=lane::K||name[t]<0)return false;
      t=name[t];
    }
    auto& memory=notebook;
    memory.read(original,turn);
    const bool examine=options.size()>1&&int(v.bar.size())>=pressure&&v.bar.size()<CAP-1&&
                       (mode!=1||v.bar.size()==CAP-2)&&v.pos.size()<F::Capacity;
    if(!turn&&!examine)return false;
    lane::Skyline g;
    if(!g.read(v,std::max(15,known)))return false;
    Context c(v,std::max(15,known)+1);
    auto forecast=[&](int x){
      return memory.prior.before(v,c,g,x,frontier::predict(v,c,x,known));
    };
    const int old=options.front().tile;
    int best=0;
    auto compare=[&](){
      F knownGraph,guaranteed;
      if(!knownGraph.prepare(v,g,3,limit)||!guaranteed.prepare(v,g,1,limit,true))return;
      std::vector<int> scores,immediate;
      int highest=0,ready=0;
      for(auto& a:options){
        int s=knownGraph.first(a.tile),r=guaranteed.first(a.tile);
        if(!s||!r||s/8==3)return;
        scores.push_back(s);immediate.push_back(r/8);
        highest=std::max(highest,s/8);
        ready=std::max(ready,r/8);
      }
      if(scores[0]/8!=highest||immediate[0]<ready||(mode<=2&&highest>0))return;
      double top=-1e30;
      int choice=-1;
      for(int j=0;j<int(options.size());++j){
        int i=options[j].tile;
        // Preserve every currently available all-bright first clear and
        // do not give up any known-graph triple within the search horizon.
        if(scores[j]/8!=highest||immediate[j]<ready)continue;
        if(mode==4&&(v.pile[old]<=0||v.pile[i]<=0))continue;
        if(mode==5&&v.type[old]!=v.type[i])continue;
        auto f=forecast(i);
        Symbols rows;rows.fill(v,c,g,i,f);
        auto q=reader->predict(rows);
        Gain value;
        if(!Gain::calculate(knownGraph,i,known,scores[j],limit,value))return;
        double probability=std::min(1.,q.lit*value.chance(q.bright));
        double waiting=std::max(0.,q.count*value.chance(q.fresh)-probability);
        if(mode==6){
          probability=0;
          for(int t=0;t<known;++t)if(f.needed[t])probability+=q.bright[t];
          probability*=q.lit;
        }
        double score=gain*std::min(1.,probability+dim*waiting)+
                     std::log(std::max(1e-15,double(options[j].prior)));
        if(score>top){choice=j;top=score;}
      }
      if(choice>0)best=choice;
    };
    if(examine&&gain>0)compare();
    if(best)std::rotate(options.begin(),options.begin()+best,options.begin()+best+1);
    if(turn)memory.commit(original,options.front().tile,forecast(options.front().tile),name);
    return best!=0;
  }
};
} // namespace anticipate
