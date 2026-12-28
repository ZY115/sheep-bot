// Independent, single-tap check of every first choice, all tray repayments
// and all attainable first discharges. Never enumerate packs in the oracle.
#include "screen.hpp"
#include "gpu/clearance.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
namespace {
using Word=std::uint32_t;
struct Answer {
  unsigned hit=0;
  int paid=-1,old=-1,total=-1;
  std::uint64_t menu=0,pairs=0;
  void absorb(const Answer& y){
    hit|=y.hit;
    menu|=y.menu;pairs|=y.pairs;
    paid=std::max(paid,y.paid);
    old=std::max(old,y.old);
    total=std::max(total,y.total);
  }
};
struct Solo {
  int n,k,tray=0,m=0,start[20]{},type[16]{};
  Word edges[16]{};
  std::vector<Answer> memo;
  Word enabled=0;
  Answer solve(Word taken,int first){
    if(memo[taken].paid>=0)return memo[taken];
    int tally[20]{};
    for(int i=0;i<n;++i)if(taken>>i&1)++tally[type[i]];
    Answer best{0,0,0,0};
    int load=0;
    for(int t=0;t<k;++t){
      int count=start[t]+tally[t];
      load+=count%3;best.total+=count/3;
      if(count>=3){
        best.hit|=1u<<t;
        best.old+=start[t];
        best.paid+=start[t]+int(first==t);
      }
    }
    if(load>=7)throw std::logic_error("overflow");
    int offset=0,released=0;
    for(int t=0;t<k;++t){
      if(best.hit>>t&1){
        for(int u=0;u<t;++u)if(best.hit>>u&1)best.pairs|=1ull<<(t*(t-1)/2+u);
        for(int m=0;m<start[t];++m)released|=1<<(offset+m);
      }
      offset+=start[t];
    }
    for(int d=0;d<(1<<tray);++d)if(!(d&~released))best.menu|=1ull<<d;
    if(std::popcount(taken)<m){
      for(int j=0;j<n;++j)if((enabled>>j&1)&&!(taken>>j&1)&&!(edges[j]&~taken)){
        int t=type[j];
        if(load<6||(start[t]+tally[t])%3==2)
          best.absorb(solve(taken|(1u<<j),first));
      }
    }
    memo[taken]=best;return best;
  }
};
}
int main(int argc,char**argv){
  int cases=argc==2?std::stoi(argv[1]):25000;
  std::mt19937 rnd(89232401);
  int active=0,partial=0,actions=0,changed=0,conflict=0,different=0,distinct=0;
  for(int trial=0;trial<cases;++trial){
    Solo a;lane::Frontier f;
    a.n=f.size=1+rnd()%14;
    a.k=1+rnd()%9;
    a.tray=std::min(int(rnd()%7),2*a.k);
    while(f.occupied<a.tray){
      int t=rnd()%a.k;if(a.start[t]==2)continue;
      ++a.start[t];++f.bar[t];++f.occupied;
    }
    for(int i=0;i<a.n;++i){
      a.type[i]=rnd()%a.k;
      if(trial%5)for(int j=0;j<i;++j)if(rnd()%(2+trial%14)==0)a.edges[i]|=1u<<j;
      bool known=trial%3||rnd()%9;
      f.add(i,a.type[i],a.edges[i],known);
      if(known&&!(a.edges[i]&~a.enabled))a.enabled|=1u<<i;
    }
    if(a.enabled!=f.enabled)return 1;
    a.m=7+rnd()%7-a.tray;
    lane::Clearance plan{};
    bool available=plan.compute(f,a.m,15000,true);
    if(!available){++partial;continue;}
    ++active;
    int lo=9,hi=0;unsigned goals=0;
    for(int i=0;i<a.n;++i){
      bool allowed=(a.enabled>>i&1)&&!a.edges[i]&&(a.tray<6||a.start[a.type[i]]==2);
      if(allowed!=bool(plan.legal>>i&1))return 2;
      if(!allowed)continue;
      ++actions;
      a.memo.assign(1<<a.n,Answer{});
      Answer expected=a.solve(1u<<i,a.type[i]);
      if(expected.menu!=plan.coverage(i)||expected.hit!=plan.variety(i)||
         std::popcount(expected.pairs)!=plan.pairCount(i))return 4;
      for(int t=0;t<a.k;++t)for(int j=0;j<t;++j)
        if(bool((expected.pairs>>(t*(t-1)/2+j))&1)!=bool(plan.pairs[j][t]>>i&1))return 5;
      for(int odds=0;odds<=2;++odds){
        auto value=plan.menu(i,odds);
        if(value+1e-4f<expected.old||value>float(a.tray)+1e-4f)return 6;
      }
      int possible=0,one=0;
      unsigned hit=0;
      for(int t=0;t<a.k;++t)if(plan.goal[t]>>i&1){
        hit|=1u<<t;
        possible+=a.start[t];
        one+=a.type[i]==t;
      }
      conflict+=possible>expected.old;
      different+=possible+one>expected.paid;
      distinct+=goals&&goals!=hit;
      goals=hit;
      lo=std::min(lo,expected.paid);hi=std::max(hi,expected.paid);
      if(expected.paid!=plan.paidBy(i)||expected.old!=plan.oldBy(i)||
         expected.total!=plan.hitsBy(i)||expected.hit!=hit){
        std::cerr<<"mismatch "<<trial<<" n "<<a.n<<" k "<<a.k<<" tray "<<a.tray
                 <<" window "<<a.m<<" first "<<i<<" got "<<plan.paidBy(i)<<" "<<plan.oldBy(i)
                 <<" "<<plan.hitsBy(i)<<" "<<hit<<" expected "<<expected.paid<<" "<<expected.old
                 <<" "<<expected.total<<" "<<expected.hit<<std::endl;
        return 3;
      }
    }
    changed+=hi>lo;
  }
  std::cout<<cases<<" deals "<<active<<" supported "<<partial<<" skipped "<<actions<<" choices "
           <<changed<<" paid varies "<<conflict<<" old conflicts "<<different<<" incl. first "
           <<distinct<<" changes in colour reach"<<std::endl;
}
