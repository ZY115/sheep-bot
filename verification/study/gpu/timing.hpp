// Exact ordering search for small sets of already chosen bright targets.
// This cost model has no part in validating actual presses or revealing tiles.
#pragma once
#include "skyline.hpp"
#include <numeric>
namespace lane {
struct Timing {
  // Simulated animation end times in milliseconds. Settled starting tray.
  // Player observes actual animations and may split this order differently.
  static int cost(const int* suits,int len,const int* held,int slot){
    int hand[K];std::copy_n(held,K,hand);
    int finish[K]={};
    int j=0,now=0,bursts=0;
    while(j<len){
      int t=suits[j];
      now=std::max(now,finish[t]);
      int busy=0;
      while(true){
        busy=0;int first=100000;
        for(int k=0;k<K;++k)if(finish[k]>now){++busy;first=std::min(first,finish[k]);}
        if(slot+3*busy<6+(hand[t]==2))break;
        if(!busy)return 1000000;
        now=first+24;
      }
      int seen[K]={};seen[t]=1;
      int end=j+1;
      while(end<len){
        int u=suits[end];
        if(finish[u]>now||slot+3*busy+end-j>=6+(hand[u]==2)){
          if(!busy&&slot+end-j+1==7&&end-j<=2&&seen[u]==end-j&&hand[u]+seen[u]==2)++end;
          break;
        }
        if(hand[u]+seen[u]>=3)break;
        ++seen[u];++end;
      }
      ++bursts;
      while(j<end){
        int u=suits[j++];
        ++slot;
        if(++hand[u]==3){finish[u]=now+1180;hand[u]=0;slot-=3;}
        if(slot>=7)return 1000000;
        now+=j==end?83:111;
      }
      now+=end==len?370:310;
    }
    // Estimate the earliest average next press. Do not spend latency
    // to gain room if the tray can already receive another ordinary tap.
    int ready=now;
    for(;;){
      int busy=0,first=100000;
      for(int k=0;k<K;++k)if(finish[k]>ready){++busy;first=std::min(first,finish[k]);}
      if(!busy||slot+3*busy<6)break;
      ready=first+24;
    }
    int residual=0;
    for(int k=0;k<K;++k)residual+=std::max(0,finish[k]-ready);
    return ready+residual/8+bursts*16;
  }
  static std::vector<int> arrange(const View& v,const std::vector<int>& line,bool fix){
    int n=int(line.size());
    if(n<2||n>6)return line;
    int tray[K]={},original[6],suit[6],choice[6],winner[6];
    for(int t:v.bar)++tray[t];
    for(int i=0;i<n;++i)original[i]=suit[i]=v.type[line[i]];
    int best=cost(original,n,tray,int(v.bar.size()));
    std::iota(winner,winner+n,0);
    // Among equal suits, retain the original order and test the permutation
    // only once. Original order wins exact ties with a different schedule.
    auto visit=[&](auto&& self,int depth,int used)->void{
      if(depth==n){
        int value=cost(suit,n,tray,int(v.bar.size()));
        if(value<best){best=value;std::copy_n(choice,n,winner);}
        return;
      }
      int seen=0;
      for(int j=0;j<n;++j)if(!(used>>j&1)&&!(seen>>original[j]&1)){
        if(!depth&&((fix&&j)||(v.bar.size()==6&&tray[original[j]]!=2)))continue;
        seen|=1<<original[j];suit[depth]=original[j];choice[depth]=j;
        self(self,depth+1,used|(1<<j));
      }
    };
    visit(visit,0,0);
    std::vector<int> output(n);
    for(int i=0;i<n;++i)output[i]=line[winner[i]];
    return output;
  }
};
} // namespace lane
