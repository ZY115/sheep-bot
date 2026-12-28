// Alternative first clicks with the same observation. Describe the shortest
// legal route to EACH possible first triple after committing one action.
// This is not a rollout. It uses the public partial order only.
#pragma once
#include "frontier.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <numeric>

namespace lane {
struct Exits {
  using F=Frontier;
  using Set=F::Set;
  int symbols=0,ways=0,shortest=8,alone=0,bright=0,brightWays=0;
  int tiles=0,paired=0,cleared=0,first[8]{},sizes[K]{},number[K]{};
  int repeats=0,singleWay=0,afterLoose=7,afterLocked=7,bestHeld=0;
  int smallest=8,largest=0,slack=0;
  Set mandatory=0,optional=0,starts=0;
  unsigned targets=0;
  static bool overflow(const F& f,Set taken,Set other){
    while(other){
      int u=f.suit[F::firstBit(other)];
      if((f.bar[u]+F::count(taken&f.color[u]))%3+F::count(other&f.color[u])>=3)return true;
      other&=~f.color[u];
    }
    return false;
  }
  // Each first triple has a unique irredundant prerequisite set: its
  // need target tiles and all of their not-yet-selected predecessors.
  // No other suit may complete before the target in such a minimal set.
  void examine(const F& f,int pick,Set lit){
    Set taken=F::bit(pick);
    int t=f.suit[pick];
    const int tray=f.occupied+1-3*(f.bar[t]==2),room=7-tray;
    const Set open=(lit&~taken);
    std::fill_n(sizes,K,8);
    for(int h=0;h<f.types;++h){
      int k=f.active[h],c=(f.bar[k]+(k==t))%3,need=3-c;
      Set subset=f.color[k]&~taken;
      if(need>room||F::count(subset)<need)continue;
      bool ready=false;
      auto use=[&](Set cell){
        int n=F::count(cell);
        if(n>room||F::count(cell&subset)!=need||overflow(f,taken,cell&~subset))return;
        ++number[k];sizes[k]=std::min(sizes[k],n);
        if(!(cell&~lit)){ready=true;++brightWays;}
        if(!ways)mandatory=cell;else mandatory&=cell;
        optional|=cell;starts|=cell&open;
        ++ways;++first[n];tiles+=n;
        shortest=std::min(shortest,n);largest=std::max(largest,n);
        smallest=std::min(smallest,n-need);
        slack+=room-n;
        alone+=n==need;
        repeats+=F::count(cell&f.color[t])>0;
        // Number of held slots that cannot be cleared by using only
        // the original lit cards, or by using the whole known graph.
        Set gone=cell|taken;
        int loose=0,locked=0;
        for(int u=0;u<K;++u){
          int held=(f.bar[u]+F::count(gone&f.color[u]))%3;
          if(!held)continue;
          Set left=f.color[u]&~gone;
          loose+=held*(held+F::count(left&lit)<3);
          locked+=held*(held+F::count(left)<3);
        }
        afterLoose=std::min(afterLoose,loose);
        afterLocked=std::min(afterLocked,locked);
      };
      for(Set a=subset;a;a&=a-1){
        Set m=f.closure[F::firstBit(a)]&~taken;
        if(F::count(m)>room)continue;
        if(need==1){use(m);continue;}
        for(Set b=a&(a-1);b;b&=b-1){
          Set u=m|(f.closure[F::firstBit(b)]&~taken);
          if(F::count(u)>room)continue;
          if(need==2){use(u);continue;}
          for(Set d=b&(b-1);d;d&=d-1)use(u|(f.closure[F::firstBit(d)]&~taken));
        }
      }
      if(number[k]){
        targets|=1u<<k;
        ++symbols;bright+=ready;singleWay+=number[k]==1;
        cleared+=c;paired+=c==2;bestHeld=std::max(bestHeld,c);
      }
    }
  }
  void write(float* x,int k,Set lit)const{
    constexpr float w=.2f;
    x[0]=symbols*w;x[1]=bright*w;x[2]=std::log1p(float(ways))*.5f;
    x[3]=std::log1p(float(brightWays))*.5f;
    x[4]=shortest*.125f;x[5]=smallest*.125f;x[6]=largest*.125f;
    x[7]=tiles*.125f/std::max(1,ways);x[8]=slack*.125f/std::max(1,ways);
    x[9]=F::count(starts)*w;x[10]=F::count(mandatory)*w;x[11]=F::count(optional)*.125f;
    x[12]=F::count(mandatory&lit)*w;x[13]=F::count(optional&lit)*.125f;
    x[14]=ways==0;x[15]=symbols==1;x[16]=ways==1;
    x[17]=cleared*w;x[18]=paired*.5f;x[19]=bestHeld*.5f;
    x[20]=alone/float(std::max(1,ways));x[21]=repeats/float(std::max(1,ways));
    x[22]=singleWay*w;x[23]=afterLoose*.125f;x[24]=afterLocked*.125f;
    x[25]=number[k]>0;x[26]=std::log1p(float(number[k]))*.5f;x[27]=sizes[k]*.125f;
    for(int j=0;j<4;++j)x[28+j]=std::log1p(float(first[1+j]))*.5f;
  }
};

struct BranchFeatures {
  using F=Frontier;
  using Set=F::Set;
  static constexpr int Dim=320;
  using Row=std::array<float,Dim>;
  using Records=std::vector<Row>;
  // Training can request a subset. The selected rows and each of their
  // features must be unchanged when unrelated alternatives are omitted.
  static bool make(const View& v,const Skyline& g,const std::vector<int>& legal,
                   const std::vector<Moments>& enc,const std::vector<Candidate>& sorted,
                   const std::vector<int>& positions,Records& rows){
    if(positions.empty()||positions.front()!=0||sorted.size()!=legal.size()||sorted.size()<2||
        enc.size()!=legal.size()||legal.size()>A||g.n>F::Capacity)return false;
    F shape;
    if(!shape.prepare(v,g,3,1024))return false;
    Set lit=0;
    int id[F::Capacity];std::fill_n(id,F::Capacity,-1);
    for(int j=0;j<int(legal.size());++j)id[legal[j]]=j;
    for(int i=0;i<g.n;++i)if(v.lit[i])lit|=F::bit(i);
    const auto& q=g.q;
    int base=sorted.front().tile;
    const auto& p=v.pos[base];
    rows.assign(positions.size(),Row{});
    Exits reference;
    for(int h=0;h<int(positions.size());++h){
      int rank=positions[h];
      if(rank<0||rank>=int(sorted.size()))return false;
      int i=sorted[rank].tile,t=v.type[i];
      if(!v.lit[i]||shape.closure[i]!=F::bit(i)||id[i]<0)return false;
      auto& row=rows[h];
      std::copy_n(enc[id[i]].sum,Features,row.data());
      prospects(q,g.option[i],row.data()+Features);
      const auto& point=v.pos[i];
      int dx=std::abs(point.x-p.x),dy=std::abs(point.y-p.y);
      auto* x=row.data()+224;
      x[0]=rank==0;x[1]=rank==1;x[2]=rank==2;x[3]=rank==3;x[4]=rank*.1f;
      x[5]=sorted[rank].prior;
      x[6]=std::log(std::max(1.e-14f,sorted[rank].prior))*.1f;
      x[7]=std::log(std::max(1.e-14f,sorted[1].prior))*.1f;
      x[8]=sorted[0].prior;
      x[9]=int(legal.size())*.05f;
      x[10]=v.type[base]==t;x[11]=v.pile[base]>0;x[12]=v.pile[i]>0;
      x[13]=dx/56.f;x[14]=dy/64.f;x[15]=dx<=8&&dy<=8;
      x[16]=float(g.depth[i]-g.depth[base])*.1f;
      x[17]=float(g.height[i]-g.height[base])*.1f;
      x[18]=point.x/56.f;x[19]=point.y/64.f;
      int aligned=0,close=0,under=0;
      for(auto f:v.fog){
        int a=std::abs(f[0]-point.x-2),b=std::abs(f[1]-point.y-2);
        aligned+=a<=6&&b<=6&&(a==2||b==2);close+=a<=6&&b<=6;under+=a<=2&&b<=2;
      }
      x[20]=aligned*.5f;x[21]=close*.5f;x[22]=under;x[23]=v.fog.size()*.1f;
      Set opened=0,potential=0,taken=F::bit(i);
      int hidden=0,shared=0,waiting=0,shallow=0,columns=0;
      for(int j=0;j<g.n;++j)if(!v.lit[j]){
        Set a=shape.closure[j];
        if(!a){++hidden;continue;}
        if(!(a&taken))continue;
        potential|=F::bit(j);columns|=1<<v.type[j];
        shared+=!!(a&F::bit(base));
        int rest=F::count(a)-2;
        if(!rest)opened|=F::bit(j);
        waiting+=rest==1;shallow+=rest<=2;
      }
      x[24]=F::count(potential)*.25f;x[25]=shared*.25f;x[26]=F::count(opened)*.5f;
      x[27]=waiting*.5f;x[28]=shallow*.25f;x[29]=hidden*.25f;
      x[30]=std::popcount(unsigned(columns))*.25f;x[31]=bool(columns&(1<<t));
      Set free=(lit&~taken)|opened;
      Exits e;
      e.examine(shape,i,free);
      if(!h)reference=e;
      e.write(row.data()+288,t,free);
      auto* y=row.data()+256;
      y[0]=F::count(e.mandatory&reference.mandatory)*.25f;
      y[1]=F::count(e.optional&reference.optional)*.125f;
      y[2]=F::count(e.optional&~reference.optional)*.125f;
      y[3]=F::count(reference.optional&~e.optional)*.125f;
      y[4]=F::count(e.starts&opened)*.5f;
      y[5]=bool(e.mandatory&opened);y[6]=bool(reference.mandatory&taken);
      y[7]=bool(e.mandatory&F::bit(base));
      y[8]=std::popcount(e.targets&~reference.targets)*.5f;
      y[9]=std::popcount(reference.targets&~e.targets)*.5f;
      int hit=q.held[t]==2,slot=q.slot+1-3*hit;
      y[10]=hit;y[11]=slot/6.f;y[12]=int(v.past.size())/240.f;
      int blocked=0,locked=0,limbo=0,spare=0,pressure=0,unseen=0;
      int near=0,marginal=0,need=0,saved=0,below=0;
      for(int u=0;u<q.types;++u){
        int held=(q.held[u]+(u==t))%3;
        int ready=held+F::count(free&shape.color[u]);
        int all=held+F::count(shape.color[u]&~taken);
        int want=(3-all%3)%3;
        blocked+=held*(ready<3);
        locked+=held*(all<3);
        limbo+=held*(e.number[u]==0);
        pressure+=held*(e.sizes[u]==7-slot);
        near+=ready>=3;marginal+=ready==2;
        unseen+=want;need+=held*want;
        saved+=ready>=3?held:0;
        spare+=all>=3&&ready<3;
        below+=ready+1>=3&&all>=3&&ready<3;
      }
      y[13]=blocked*.25f;y[14]=locked*.25f;y[15]=limbo*.25f;
      y[16]=spare*.25f;y[17]=near*.25f;y[18]=marginal*.25f;
      y[19]=unseen*.0625f;y[20]=need*.125f;y[21]=saved*.25f;
      y[22]=pressure*.25f;y[23]=below*.25f;
      F work=shape;
      int result=work.first(i);
      y[24]=result>0;y[25]=(result/8)*.33333333f;y[26]=(result%8)*.125f;
      y[27]=g.option[i].n==0;
      y[28]=F::count(free)*.05f;
      y[29]=F::count(opened&e.optional)*.5f;
      y[30]=bool(e.starts&F::bit(base));y[31]=bool(reference.starts&taken);
    }
    return true;
  }
};
} // namespace lane
