#include "quota.hpp"
#include <iostream>
#include <random>
using namespace quota;
using namespace std;

// Pixel-by-pixel coverage, without any of the bit masks used in the bound.
struct Tiny {
  int n;
  vector<Tile> a;
  int needs[18]{};
  vector<int> exposure;
  explicit Tiny(const vector<Tile>& deck):n(int(deck.size())),a(deck),exposure(1<<n,-1){
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(a[j].z>a[i].z&&
          abs(a[i].x-a[j].x)<8&&abs(a[i].y-a[j].y)<8)needs[i]|=1<<j;
  }
  int shown(int done){
    int& answer=exposure[done];
    if(answer>=0)return answer;
    answer=done;
    for(int i=0;i<n;++i)if(!(done>>i&1)){
      int above=needs[i]&~done;
      int pixels=above?0:64;
      if(above)for(int x=a[i].x;x<a[i].x+8;++x)
        for(int y=a[i].y;y<a[i].y+8;++y){
          bool visible=true;
          for(unsigned bits=above;bits;bits&=bits-1){
            const auto& v=a[countr_zero(bits)];
            if(x>=v.x&&x<v.x+8&&y>=v.y&&y<v.y+8){visible=false;break;}
          }
          pixels+=visible;
        }
      if(pixels>=26)answer|=1<<i;
    }
    return answer;
  }
};

int main(int argc,char**argv){
  if(argc!=2)return 1;
  int total=stoi(argv[1]);
  mt19937 rng(73011437);
  long long states=0,entries=0,cuts=0,winning=0,fixed=0,partial=0,blocked=0,pruned=0,advance=0,unlocked=0;
  for(int run=0;run<total;++run){
    int n=12+run%3*3;
    vector<Tile> a;
    for(int i=0;i<n;++i){
      int w=4+run%17;
      a.push_back({int(rng()%w),int(rng()%w),i,run%4==0?i%(n/3):i/3});
    }
    shuffle(a.begin(),a.end(),rng);
    Tiny ref(a);
    int done=0;
    vector<int> order;
    int tray[32]{},hold=0;
    while(true){
      vector<int> lit;
      for(int j=0;j<n;++j)if(!(done>>j&1)&&!(ref.needs[j]&~done)&&
        (hold<6||tray[a[j].t]==2))lit.push_back(j);
      if(lit.empty())break;
      int i=lit[rng()%lit.size()];
      done|=1<<i;order.push_back(i);
      ++hold;
      if(++tray[a[i].t]==3){tray[a[i].t]=0;hold-=3;}
    }
    Geometry g(a);
    Envelope e(g,order,run%2?60000:4+run%15);
    partial+=e.panels.size()>1;
    vector<int> seq;
    for(int i:e.faceOrder)seq.push_back(a[i].t);
    vector<vector<int>> maxSeen(n+1,vector<int>(n+1));
    for(int d=0;d<(1<<n);++d){
      bool ideal=true;
      for(int j=0;j<n&&ideal;++j)if((d>>j&1)&&(ref.needs[j]&~d))ideal=false;
      if(!ideal)continue;
      ++states;
      int at=popcount(unsigned(d)),p=0,h=popcount(unsigned(ref.shown(d)));
      while(p<int(order.size())&&(d>>order[p]&1))++p;
      for(int j=0;j<=p;++j)maxSeen[j][at]=max(maxSeen[j][at],h);
    }
    done=0;
    bool had[2]{};
    for(int k=0;k<=int(order.size());++k){
      int seen=ref.shown(done);
      for(int j=0;j<n;++j)require(bool(seen>>j&1)==(e.first[j]<=k));
      auto upper=e.upper(k);
      for(int b=0;b+k<=n;++b){
        require(upper[b]>=maxSeen[k][b+k]);
        if(e.panels.size()==1)require(upper[b]==maxSeen[k][b+k]);
        ++entries;
      }
      for(int mode:{0,1}){
        auto r=e.deficit(k,mode);bool dead=r.g>0;
        require(!had[mode]||dead);had[mode]=dead;
        if(dead){
          require(r.need+k==3*r.g+3&&r.available<r.g);
          // Enumerate every legal future reveal order until this deadline.
          // No memo by removed set: equal sets can have different labels.
          vector<int> face(n,-1);for(int j=0;j<n;++j)if(seen>>j&1)face[j]=a[j].t;
          int counts[32]{},used=0;
          for(int j=0;j<n;++j)if(done>>j&1)++counts[face[j]];
          for(int& q:counts){q%=3;used+=q;}
          int budget=80000;
          auto walk=[&](auto&& self,int gone,int slot)->bool{
            ++pruned;
            if(!--budget)return false;
            int cursor=popcount(unsigned(ref.shown(gone)));
            int clicks=popcount(unsigned(gone));
            require(clicks<=k+r.need);
            for(int j=0;j<n;++j)if(!(gone>>j&1)&&!(ref.needs[j]&~gone)){
              int t=face[j];require(t>=0);
              if(slot>=6&&counts[t]!=2)continue;
              require(clicks<k+r.need);
              int next=gone|(1<<j);
              int added=ref.shown(next)&~ref.shown(gone),c=cursor;
              for(int v=0;v<n;++v)if(added>>v&1)face[v]=seq[c++];
              int delta=counts[t]==2?-2:1;
              counts[t]+=delta;
              bool ok=self(self,next,slot+delta);
              counts[t]-=delta;
              for(int v=0;v<n;++v)if(added>>v&1)face[v]=-1;
              if(!ok)return false;
            }
            return true;
          };
          if(walk(walk,done,used))++fixed;else ++blocked;
          ++cuts;
          advance+=r.need>0;
          unlocked+=!mode;
        }
      }
      if(k<int(order.size()))done|=1<<order[k];
    }
    if(int(order.size())==n){
      require(!had[0]&&!had[1]);++winning;
    }else require(had[1]);
  }
  cout<<total<<" boards "<<partial<<" relaxed "<<states<<" ideals "<<entries
      <<" bounds "<<cuts<<" certificates "<<winning<<" actual clears "
      <<fixed<<" exhaustive "<<blocked<<" capped "<<pruned<<" prefix checks "<<advance<<" positive horizon "<<unlocked<<" count-only\n";
  require(total>0&&partial>0&&fixed>0&&winning>0);
}
