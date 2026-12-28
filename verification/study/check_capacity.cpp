// Independent tap-by-tap search on small partial orders. No union of
// targets, packing, grouping order or exchange arguments in the oracle.
#include "screen.hpp"
#include "gpu/space.hpp"
#include <iostream>
#include <random>

namespace {
using Set=lane::Capacity::Bits;
struct Simple {
  int n=0,k=0,held[20]{},label[20]{},cap=7;
  Set parents[20]{};
  std::vector<int8_t> memo;
  int play(Set gone,int used){
    if(memo[gone]>=0)return memo[gone];
    int best=0;
    if(used<cap)for(int j=0;j<n;++j){
      if((gone>>j&1)||(parents[j]&~gone))continue;
      int t=label[j],old=held[t];
      if(used+1==cap&&old!=2)continue;
      bool hit=old==2;
      held[t]=(old+1)%3;
      int success=hit+play(gone|(1ull<<j),used+1-3*hit);
      held[t]=old;
      best=std::max(best,success);
      if(best>=3)break;
    }
    return memo[gone]=int8_t(best);
  }
  int force(int j,int used){
    int t=label[j],old=held[t];
    if(used>=cap||(used+1==cap&&old!=2))return 0;
    bool hit=old==2;
    held[t]=(old+1)%3;
    int result=hit+play(1ull<<j,used+1-3*hit);
    held[t]=old;
    return std::min(result,3);
  }
};
}

int main(){
  std::mt19937 r(36714201);
  int cases=0,refused=0,legal=0,cross=0,ample=0,positive[9]{},mixed[9]{};
  for(int z=0;z<52000;++z){
    Simple s;
    lane::Frontier f;
    int free[20]{},used=r()%7;
    s.n=f.size=1+r()%14;s.k=1+r()%8;
    used=std::min(used,2*s.k);
    while(f.occupied<used){
      int t=r()%s.k;
      if(s.held[t]<2){++s.held[t];++f.bar[t];++f.occupied;}
    }
    for(int i=0;i<s.n;++i){
      s.label[i]=r()%s.k;
      if(z%7)for(int j=0;j<i;++j)if(r()%(2+z%12)==0)s.parents[i]|=1ull<<j;
      f.add(i,s.label[i],s.parents[i]);
      free[s.label[i]]+=!s.parents[i];
    }
    int groups=0;
    Set choices=0;
    for(int i=0;i<s.n;++i)if(!s.parents[i]&&(used<6||s.held[s.label[i]]==2))choices|=1ull<<i;
    for(int t=0;t<s.k;++t)groups+=s.held[t]+free[t]>=3;
    lane::Space p{};
    bool ok=p.evaluate(f,groups);
    if(!choices){if(ok||p.legal)return 1;continue;}
    if(!ok){
      ++refused;
      float x[32];
      p.encode(lane::Capacity::first(choices),x);
      if(p.num<=p.Limit||std::any_of(x,x+32,[](float y){return y!=0;}))return 2;
      continue;
    }
    ++cases;
    if(p.legal!=choices)return 3;
    lane::Stats q{};
    q.slot=used;
    int cards[20]{},bright=0;
    for(int t=0;t<s.k;++t){
      q.held[t]=s.held[t];q.free[t]=free[t];
      q.hit+=s.held[t]==2&&free[t]>0;
      bright+=(s.held[t]+free[t])/3;
    }
    for(int i=0;i<s.n;++i){
      Set m=s.parents[i];
      int a=m?p.first(m):-1;
      int b=(m&(m-1))?p.first(m&(m-1)):-1;
      cards[i]=p.face(s.label[i],!m,a,b,p.count(m));
    }
    for(int j=0;j<9;++j){
      if(p.out[j]&~choices)return 4;
      mixed[j]+=p.out[j]&&p.out[j]!=choices;
    }
    for(int b=0;b<3;++b){
      s.cap=7-b;s.memo.assign(1<<s.n,-1);
      for(int i=0;i<s.n;++i)if(choices>>i&1){
        ++legal;
        int expected=s.force(i,used);
        if(bright>=3){
          int cost=p.shortPath(i,cards,s.n,q);
          ++ample;
          if((cost<=s.cap-used?3:0)!=expected){
            std::cerr<<"wide shortcut at "<<z<<" choice "<<i<<" slots "<<s.cap<<" in use "
                     <<used<<" expected "<<expected<<" deadline "<<cost<<"\n";return 7;
          }
        }
        for(int j=0;j<3;++j){
          int d=b*3+j,yes=(p.out[d]>>i)&1;
          positive[d]+=yes;
          if(yes!=(j<expected)){
            std::cerr<<"mismatch at "<<z<<" capacity "<<s.cap<<" pick "<<i<<" wanted "<<expected<<" group "<<j+1<<" got "<<yes<<"\n";
            return 5;
          }
        }
        if(b==0){
          f.horizon=3;f.limit=100000;
          if(f.first(i)/8!=expected)return 6;
          ++cross;
        }
      }
    }
  }
  std::cout<<cases<<" nonempty graphs, "<<refused<<" over cap, "<<legal<<" slot/action pairs, "
           <<cross<<" cross-checks, "<<ample<<" bright shortcuts\n";
  for(int i=0;i<9;++i)std::cout<<"slots "<<7-i/3<<" groups "<<1+i%3<<" feasible "<<positive[i]<<" mixed views "<<mixed[i]<<"\n";
}
