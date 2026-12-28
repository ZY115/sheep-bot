#pragma once
namespace study {
using namespace sheep;
inline int guardLevel=4, latePercent=0;
inline void step(int moves) {record->moves=moves;}
inline void begin(const View& v,const Budget& b,int round) {
  auto& r=*record;
  if(!r.details)return;
  if(round)r.trace<<",,,\n";
  r.first=true;r.draw=0;
  Digest d;
  d.positions(v.pos);d.take(v.type);d.take(v.lit);d.take(v.pile);
  d.positions(v.past);d.take(v.pastType);d.take(v.bar);
  for(auto xy:v.fog)d.take(xy);
  d.add(v.last);d.add(v.lastType);
  r.trace<<r.moves<<','<<round<<','<<b.seed<<','<<d.h<<',';
  for(int t:v.bar)r.trace<<t<<' ';
  r.trace<<',';
  for(size_t i=0;i<v.type.size();++i)
    r.trace<<v.type[i]<<':'<<int(v.lit[i])<<':'<<v.pile[i]<<' ';
  r.trace<<',';
}
inline void guessed(const std::vector<Guess>& g,Time::time_point start) {
  auto& r=*record;
  if(r.profile)r.ms[INFER]+=elapsed(start);
  if(!r.details)return;
  Digest d;d.positions(g.at(0).b.pos);
  r.layout=d.h;
}
inline bool late(const View& v,const Plan& p) {
  return (100.-latePercent)*double(v.past.size())>=latePercent*p.left;
}
inline void guard(const View& v,Plan& p,const Budget&) {
  Timer timer(GUARD);
  auto& r=*record;
  if(r.details){
    r.trace<<r.layout<<','<<r.draw<<',';
    for(const auto& c:p.c)
      r.trace<<c.tile<<':'<<c.runs<<':'<<c.prior<<':'<<c.win<<':'<<c.value<<' ';
    r.trace<<',';
    for(int i:p.line)r.trace<<i<<' ';
    r.trace<<',';
  }
  bool changed=false;
  if(guardLevel && late(v,p)) {
    bool reorder = !p.line.empty() && !p.c.empty() && p.line.front()!=p.c.front().tile;
    if(!reorder || guardLevel>=3)
      changed=protectKnown(v,p,1,guardLevel==1?0:guardLevel>=4?3:2);
  }
  if(changed) {
    ++r.interventions;
    r.changes.push_back(r.moves);
    r.next.push_back(-1);
  }
  if(r.details)r.trace<<changed<<',';
}
inline void plan(const Plan& p,int round) {
  auto& r=*record;
  if(!r.details)return;
  for(int i:p.line)r.trace<<i<<' ';
}
inline void action(const Plan& p,int review,int change,Time::time_point start) {
  auto& r=*record;
  r.decisions.push_back(elapsed(start));
  if(!r.details)return;
  r.trace<<',';
  for(int i:p.line)r.trace<<i<<' ';
  r.trace<<','<<review<<','<<change<<'\n';
}
inline void click(int moves,bool hit) {
  if(!hit)return;
  auto& r=*record;
  for(int i=int(r.changes.size())-1;i>=0 && r.next[size_t(i)]<0;--i)
    r.next[size_t(i)]=moves-r.changes[size_t(i)];
}
} // namespace study
