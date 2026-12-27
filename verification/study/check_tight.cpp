// Brute-force all orders through the first clear. The reference sees
// immediate blockers only. Check the waiting-time recurrence separately.
#include "screen.hpp"
#include "gpu/tight.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using lane::Tight;
using lane::Frontier;
using Mask=Frontier::Set;
struct Small {
  int n=0,bar[8]{},type[14]{};
  Mask need[14]{};
  bool slack=false;
  double e[5][5]{};
  double price[5][14];
  Mask entry[5]{};
  double best[5]{};
  Small(){
    for(int j=0;j<5;++j){best[j]=Tight::unknown;std::fill_n(price[j],14,best[j]);}
  }
  void walk(Mask used,int first,int room){
    if(slack)return;
    for(int i=0;i<n;++i){
      Mask b=Mask(1)<<i;
      if((b&used)||(need[i]&~used))continue;
      int j=first<0?i:first,t=type[i];
      if(bar[t]==2){
        if(room>1){slack=true;return;}
        int copies[8]{};
        for(int k=0;k<n;++k)if(!((used|b)&(Mask(1)<<k)))++copies[type[k]];
        int a=0,c=0;
        for(int s=0;s<8;++s)if(t!=s&&bar[s]){
          a+=copies[s]+bar[s]==2;
          c+=copies[s]+bar[s]==1;
        }
        double costs[5]={double(c),double(a+2*c),e[a][c],double(a+c),double(8*c+a)};
        for(int h=0;h<5;++h){
          price[h][j]=std::min(price[h][j],costs[h]);
          if(costs[h]<best[h]-1.e-9){best[h]=costs[h];entry[h]=0;}
          if(type[j]!=t&&std::abs(costs[h]-best[h])<1.e-9)entry[h]|=Mask(1)<<j;
        }
      }else if(room>1){
        ++bar[t];walk(used|b,j,room-1);--bar[t];
      }
    }
  }
};
int main(int argc,char** argv){
  std::mt19937 gen(8212097);
  int tests=argc>1?std::stoi(argv[1]):30000;
  lane::Requests e;
  Small base;
  for(int u=0;u<=4;++u)for(int v=0;v<=4-u;++v){
    // Propagate the transient distribution for 1,000 draws over 8 suits.
    double p[5][5]{};p[u][v]=1.;
    for(int k=0;k<1000;++k){
      double q[5][5]{};
      for(int i=0;i<=4;++i)for(int j=0;i+j<=4;++j)if(i+j){
        double r=p[i][j]/8.;
        base.e[u][v]+=r;
        q[i][j]+=(8-i-j)*r;
        if(i)q[i-1][j]+=i*r;
        if(j)q[i+1][j-1]+=j*r;
      }
      std::memcpy(p,q,sizeof p);
    }
    if(std::abs(base.e[u][v]-e.e[u][v])>1.e-11)throw std::logic_error("expected draws");
  }
  int saturated=0,distinct=0,values=0;
  for(int j=0;j<tests;++j){
    Small a=base;
    Frontier f;
    a.n=f.size=2+int(gen()%12);
    int colors=3+int(gen()%6);
    f.occupied=3+int(gen()%3);
    for(int k=0;k<f.occupied;){
      int t=gen()%colors;
      if(a.bar[t]<2){++a.bar[t];++f.bar[t];++k;}
    }
    for(int i=0;i<a.n;++i){
      a.type[i]=gen()%colors;
      if(i>=2)for(int k=0;k<i;++k)if(gen()%5==0)a.need[i]|=Mask(1)<<k;
      f.add(i,a.type[i],a.need[i]);
    }
    a.walk(0,-1,7-f.occupied);
    for(int c=0;c<5;++c){
      Tight t;
      bool usable=t.inspect(f,c+1);
      if(usable!=(!a.slack&&a.best[c]<Tight::unknown))throw std::logic_error("saturation");
      if(!usable)continue;
      saturated+=c==0;
      distinct+=c==2&&t.highest>t.lowest;
      Mask mask=0,seen=0;
      for(int k=0;k<a.n;++k){
        if(std::abs(a.price[c][k]-t.price[k])>1.e-9)throw std::logic_error("least requests");
        if(std::abs(a.price[c][k]-a.best[c])<1.e-9)mask|=Mask(1)<<k;
        if(a.price[c][k]<Tight::unknown)seen|=Mask(1)<<k;
        ++values;
      }
      if(t.best!=mask||t.supported!=seen||t.entry!=a.entry[c])throw std::logic_error("coverage");
    }
  }
  std::cout<<tests<<" cases "<<saturated<<" saturated "<<distinct<<" different prices "<<values
           <<" costs, 15 waiting times matched\n";
}
