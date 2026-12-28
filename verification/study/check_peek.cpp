// Independent tap-by-tap dynamic program. One hidden tile becomes
// available after the first visit to any of the designated pile tops.
#include "screen.hpp"
#include "gpu/peek.hpp"
#include <random>
#include <iostream>
#include <stdexcept>

namespace {
using lane::Peek;
using lane::Frontier;
using Mask=unsigned;
struct Facts {
  static constexpr int D=8;
  int counts[D]{},k=0,size=0,held=0,hits=0,units=0;
};
struct Brute {
  int n=0,k=0,horizon=0,credit=0,tray[8]{},tile[16]{},weight[8]{},mass=0;
  Mask parent[16]{},known=0,piles=0;
  struct Result{
    int shared=-1,blind=0,each[8]{};
    void merge(const Result& q){
      blind=std::max(blind,q.blind);shared=std::max(shared,q.shared);
      for(int t=0;t<8;++t)each[t]=std::max(each[t],q.each[t]);
    }
  };
  std::vector<Result> memo;
  std::vector<int> after;
  Facts state(Mask m,int used=-1)const{
    Facts a{};
    for(int t=0;t<k;++t)a.counts[t]=tray[t]+(used==t);
    for(int i=0;i<n;++i)if(m>>i&1)++a.counts[tile[i]];
    for(int t=0;t<k;++t){
      int c=a.counts[t];
      a.held+=c%3;
      a.hits+=c/3;
      a.units+=8*(c/3)+(c>=3?credit*tray[t]:0);
    }
    if(a.held>6||a.hits>horizon)throw std::logic_error("oracle");
    return a;
  }
  bool can(const Facts& s,Mask m,int i){
    return (known>>i&1)&&!(m>>i&1)&&!(parent[i]&~m)&&(s.held<6||s.counts[tile[i]]%3==2);
  }
  int spent(Mask m,int x){
    int& v=after[m*k+x];
    if(v>=0)return v;
    Facts s=state(m,x);
    v=s.units;
    if(s.hits<horizon)for(int i=0;i<n;++i)if(can(s,m,i))
      v=std::max(v,spent(m|(1u<<i),x));
    return v;
  }
  Result run(Mask m){
    auto& best=memo[m];
    if(best.shared>=0)return best;
    Facts s=state(m);
    best.blind=s.units;best.shared=mass*s.units;
    std::fill_n(best.each,k,s.units);
    if(s.hits<horizon){
      for(int i=0;i<n;++i)if(can(s,m,i))best.merge(run(m|(1u<<i)));
      if(m&piles){
        best.shared=0;
        for(int t=0;t<k;++t){
          if(s.held<6||s.counts[t]%3==2)best.each[t]=std::max(best.each[t],spent(m,t));
          best.shared+=best.each[t]*weight[t];
        }
      }
    }
    return best;
  }
};

void check(bool condition){if(!condition)throw std::logic_error("peek invariant");}
}
int main(int argc,char** argv){
  int trials=argc>1?std::stoi(argv[1]):5000;
  std::mt19937 rnd(8490271);
  long long expanded=0,choices=0,positive=0,gap=0,large=0,optimal=0,limits=0;
  int supported=0,pivot=0;
  for(int trial=0;trial<trials;++trial){
    Frontier f;
    Brute b;
    b.k=2+rnd()%6;
    b.n=f.size=3+rnd()%10;
    b.horizon=1+rnd()%4;
    b.credit=trial%3==0?0:trial%3==1?1:8;
    int occupied=std::min(int(rnd()%7),2*b.k);
    while(f.occupied<occupied){
      int t=rnd()%b.k;
      if(b.tray[t]==2)continue;
      ++f.occupied;++b.tray[t];++f.bar[t];
    }
    for(int t=0;t<b.k;++t){
      b.weight[t]=trial%5?1+rnd()%6:1;
      b.mass+=b.weight[t];
    }
    for(int i=0;i<b.n;++i){
      int t=b.tile[i]=rnd()%b.k;
      if(i>=2&&trial%4)for(int j=0;j<i;++j)if(rnd()%(3+trial%10)==0)b.parent[i]|=1u<<j;
      bool visible=i<2||trial%3||rnd()%8;
      if(visible)b.known|=1u<<i;
      if(visible&&!b.parent[i]&&(!i||rnd()%4==0))b.piles|=1u<<i;
      f.add(i,t,b.parent[i],visible);
    }
    b.memo.resize(1u<<b.n);
    b.after.assign((1u<<b.n)*b.k,-1);
    Peek eval(f,b.piles,b.k,b.horizon,b.credit,1000000,b.weight);
    Peek few(f,b.piles,b.k,b.horizon,b.credit,1+rnd()%18,b.weight);
    auto start=b.state(0);
    int maximum=-1,best=-1,hypothetical=-1,real=-1;
    for(int i=0;i<b.n;++i)if(b.can(start,0,i)){
      ++choices;
      auto a=b.run(1u<<i);
      auto c=eval.choice(i);
      if(eval.stop||c.face[lane::K]!=a.blind||c.shared!=a.shared){
        std::cerr<<"mismatch trial "<<trial<<" start "<<i<<" n "<<b.n<<" types "<<b.k
          <<" depth "<<b.horizon<<" paid "<<b.credit<<" tray "<<occupied
          <<" masks "<<b.piles<<" oracle "<<a.blind<<","<<a.shared<<" actual "
          <<int(c.face[lane::K])<<","<<c.shared<<std::endl;
        return 2;
      }
      for(int t=0;t<b.k;++t)check(c.face[t]==a.each[t]);
      int upper=c.total(b.weight,b.k);
      check(upper>=c.shared&&c.shared>=a.blind*b.mass);
      if(b.piles>>i&1)check(c.shared==upper);
      if(upper>hypothetical){hypothetical=upper;real=c.shared;}
      if(c.shared>maximum){maximum=c.shared;best=upper;}
      gap+=upper>c.shared;large+=upper>=c.shared+b.mass;
      positive+=c.shared>b.mass*a.blind;
      if(!few.stop){
        auto x=few.choice(i);
        if(few.stop)++limits;
        else check(x.shared==c.shared);
      }
    }
    expanded+=eval.nodes;supported+=maximum>=0;
    pivot+=real<maximum;optimal+=best<hypothetical;
  }
  std::cout<<trials<<" deals "<<supported<<" supported "<<choices<<" choices "<<expanded
    <<" nodes "<<positive<<" improvements "<<gap<<" premature "<<large<<" one-unit gaps "
    <<pivot<<" prefix changes "<<optimal<<" upper differs "<<limits<<" capped"<<std::endl;
}
