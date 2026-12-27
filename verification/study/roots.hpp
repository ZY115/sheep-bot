// Optional study instrumentation. No real board, answer or sampling RNG is
// available here. Capture the first search only, including its review.
#pragma once
#include "metrics.hpp"
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace roots {
using study::Time;
inline int parameter(const char* key,int fallback=0){
  auto value=std::getenv(key);return value&&*value?std::stoi(value):fallback;
}
inline const int mode=parameter("STUDY_ROOT"), logging=parameter("STUDY_AUDIT");
inline thread_local int treatment=mode; // bits: 1=keep width, 2=first visit
struct Row {
  int tile,x,y,z,kind,legal=0,hits=0,dedup=0,limit=0;
  int deals=0,available=0,rank=0,retained=0,reserved=0,runs=0,route=-1;
  double coarse=-1,prior=-1,win=0,value=0;
  bool lit=false;
};
inline int tip(const auto& line){return line.empty()?-1:line.front();}
struct Snapshot {
  uint64_t hash=0,seed=0;
  int slot=0,after=0,arm=0,call=0,budget=0,engine=0,paired=0;
  int winner=-1,ahead=-1,guard=-1,hard=0,proven=0;
  uint64_t layout=0;
  double elapsed=0,left=0;
  Time::time_point start;
  std::vector<Row> rows;
  int sizes[3]={},nt=0;
  double mean=0;
  void begin(const auto& v,const auto& b,int round){
    start=Time::now();seed=b.seed;after=int(v.past.size());arm=treatment;call=round;
    budget=b.rollouts;hard=b.hard;slot=int(v.bar.size());
    study::Digest d;
    d.positions(v.pos);d.take(v.type);d.take(v.lit);d.take(v.pile);
    d.positions(v.past);d.take(v.pastType);d.take(v.bar);
    for(auto xy:v.fog)d.take(xy);
    d.add(v.last);d.add(v.lastType);
    hash=d.h;
    for(int i=0;i<int(v.pos.size());++i){
      auto p=v.pos[i];
      Row row{i,p.x,p.y,p.z,v.type[i]};
      row.lit=v.lit[i];
      row.legal=row.lit&&row.kind>=0&&(slot<6||std::count(v.bar.begin(),v.bar.end(),row.kind)==2);
      rows.push_back(row);
    }
  }
  Row* get(int i){return i>=0&&i<int(rows.size())?&rows[i]:nullptr;}
  void geometry(const auto& gs){
    std::vector<int> n;
    study::Digest d;
    for(const auto& g:gs){
      n.push_back(g.b.n-int(g.s.last>=0));d.positions(g.b.pos);
    }
    layout=d.h;
    if(!n.empty()){
      std::sort(n.begin(),n.end());nt=int(n.size());
      sizes[0]=n[nt/20];sizes[1]=n[nt/2];sizes[2]=n[(19*nt-1)/20];
      for(int x:n)mean+=double(x)/nt;
    }
  }
  void finish(const auto& p){
    if(!p.c.empty())winner=p.c.front().tile;
    ahead=tip(p.line);left=p.left;
    for(auto& c:p.c)if(Row* r=get(c.tile)){
      if(!engine)r->retained=1;
      r->runs=c.runs;r->win=c.win;r->value=c.value;r->route=c.routeMoves;
      if(r->prior<0)r->prior=c.prior;
    }
  }
};
inline thread_local Snapshot* active=nullptr;
struct Log {
  std::ofstream file,taps;
  int id=-1,number=0;
  bool opened=false;
  Snapshot at[2];
  void open(const std::string& prefix,int i){
    id=i;opened=true;
    file.open(prefix+".roots.csv");taps.open(prefix+".taps.csv");
    if(!file||!taps)throw std::runtime_error("cannot open root trace");
    file<<"case,after,arm,round,seed,view,slot,budget,hard,engine,paired,worlds,p05,p50,p95,mean,left,"
          "top,ahead,guard,final,reviews,changes,ms,tile,x,y,z,kind,legal,reason,hit_pruned,"
          "dup_pruned,unsafe,pre,prior,rank,keep,offers,compatible,reserved,free,runs,win,value,route,layout,proven\n"
        <<std::setprecision(10);
    taps<<"case,after,step,tile,judge\n";
  }
  void begin(const auto& v,const auto& b,int round){
    if(!opened)return;
    if(round<0||round>1)throw std::logic_error("review round");
    number=round+1;
    active=&at[round];
    *active=Snapshot{};
    active->begin(v,b,round);
  }
  void end(const auto& p){
    if(!active)return;
    active->guard=tip(p.line);
    active->elapsed=study::elapsed(active->start);
    active=nullptr;
  }
  void flush(const auto& answer,int review,int change){
    if(!opened)return;
    for(int j=0;j<number;j++){
      auto& s=at[j];
      for(auto& r:s.rows)if(r.lit){
        const char* why=!r.legal?"capacity":r.retained?(s.engine?"kept":"shortcut"):
          r.rank?"width":r.hits?"hit":r.dedup?"duplicate":r.limit?"blocked":"absent";
        file<<id<<','<<s.after<<','<<s.arm<<','<<s.call<<','<<s.seed<<','<<s.hash<<','<<s.slot<<','
            <<s.budget<<','<<s.hard<<','<<s.engine<<','<<s.paired<<','<<s.nt<<','<<s.sizes[0]<<','
            <<s.sizes[1]<<','<<s.sizes[2]<<','<<s.mean<<','<<s.left<<','<<s.winner<<','<<s.ahead<<','
            <<s.guard<<','<<tip(answer.line)<<','<<review<<','<<change<<','<<s.elapsed<<','<<r.tile<<','
            <<r.x<<','<<r.y<<','<<r.z<<','<<r.kind<<','<<r.legal<<','<<why<<','<<r.hits<<','<<r.dedup<<','
            <<r.limit<<','<<r.coarse<<','<<r.prior<<','<<r.rank<<','<<r.retained<<','<<r.deals<<','
            <<r.available<<','<<r.reserved<<','<<(s.engine?r.runs-r.reserved:0)<<','<<r.runs<<','<<r.win<<','<<r.value<<','<<r.route<<','
            <<s.layout<<','<<s.proven<<'\n';
      }
    }
  }
  void tap(int step,int tile,int judge){
    if(opened)taps<<id<<','<<at[0].after<<','<<step<<','<<tile<<','<<judge<<'\n';
  }
  void close(){
    if(!opened)return;
    file.close();taps.close();
    if(!file||!taps)throw std::runtime_error("root write failed");
  }
};
inline thread_local Log* log=nullptr;
inline void reject(int tile,int why){
  if(active)if(auto r=active->get(tile)){
    if(why==1)++r->hits;
    if(why==2)++r->dedup;
    if(why==3)++r->limit;
  }
}
inline void filter(auto& candidates,int width,bool root){
  if(root&&active){
    int order=0;active->engine=1;
    for(auto& c:candidates){
      ++order;
      if(auto* r=active->get(c.tile)){r->prior=c.prior;r->rank=order;}
    }
  }
  if(!(root&&(treatment&1))&&int(candidates.size())>width)candidates.resize(size_t(width));
  if(root&&active)for(auto& c:candidates)if(auto* r=active->get(c.tile))r->retained=1;
}
// Consume existing trials. A compulsory visit always uses a legal index
// for the current hypothesis. A skipped edge is tried on a later one.
struct Tickets {
  std::vector<char> used;
  int left=0;
  Tickets(const auto& c,const auto& can,bool root,bool paired,int threads){
    if(!root)return;
    if(threads!=1&&(treatment||active))throw std::runtime_error("one worker per game");
    if(treatment&2){left=int(c.size());used.assign(c.size(),0);}
    if(active){
      active->paired=paired;
      for(size_t i=0;i<c.size();++i)if(auto* row=active->get(c[i].tile)){
        row->deals=int(can.size());
        for(const auto& g:can)row->available+=g[i];
      }
    }
  }
  int select(const auto& tree,const auto& can,const auto& c){
    if(left)for(int j=0;j<int(used.size());++j)if(!used[j]&&can[j]){
      --left;used[j]=1;
      if(active)if(auto* row=active->get(c[j].tile))++row->reserved;
      return j;
    }
    return tree.start(can);
  }
};
} // namespace roots
