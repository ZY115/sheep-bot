// Independent tap-by-tap oracle. No ancestor sets or triple grouping.
// Compare intervals after interruption, threshold changes and completion.
#include "horizon.hpp"
#include <iostream>
#include <random>
#include <memory>
using namespace certificate;
struct Brute {
  const vector<Tile>& cards;
  int cap;
  vector<int> memo;
  Brute(const vector<Tile>& v,int b):cards(v),cap(b),memo(1<<v.size(),-1){}
  bool open(int used,int i)const{
    if((used>>i)&1)return false;
    auto& a=cards[i];
    for(int j=0;j<int(cards.size());++j){
      auto& b=cards[j];
      if(!((used>>j)&1)&&b.z>a.z&&abs(a.x-b.x)<8&&abs(a.y-b.y)<8)return false;
    }
    return true;
  }
  int answer(int used,int tray,array<int,32> cnt,int pick){
    int t=cards[pick].t;
    cnt[t]=(cnt[t]+1)%3;
    int hit=cnt[t]==0;
    return tray+1-3*hit>=cap?0:hit+reach(used|(1<<pick),tray+1-3*hit,cnt);
  }
  int reach(int used,int tray,const array<int,32>& cnt){
    int& value=memo[used];
    if(value>=0)return value;
    value=0;
    for(int i=0;i<int(cards.size());++i)if(open(used,i))
      value=max(value,answer(used,tray,cnt,i));
    return value;
  }
};
int main(int argc,char** argv){
  int games=argc>1?stoi(argv[1]):3000;
  mt19937 gen(322995751);
  int64_t actions=0,partial=0,live=0,limited=0;
  for(int game=0;game<games;++game){
    int m=2+gen()%4,n=3*m;
    vector<Tile> layout;
    const int side=2+gen()%4;
    for(int i=0;i<n;++i)layout.push_back({int(gen()%side)*5,int(gen()%side)*5,int(gen()%8),i/3});
    shuffle(layout.begin(),layout.end(),gen);
    auto q=make_unique<Judge>(layout,256);
    vector<Brute> oracle;
    vector<Horizon> methods;
    for(int cap=4;cap<=7;++cap){
      oracle.emplace_back(layout,cap);methods.emplace_back(*q,cap);
    }
    auto s=q->start;
    int used=0,tray=0;
    array<int,32> cnt{};
    while(s.n){
      vector<int> legal;
      for(int i=0;i<n;++i){
        int p=q->order[i],t=layout[i].t;
        bool ok=oracle[0].open(used,i)&&(tray<6||cnt[t]==2);
        require(ok==(q->lit(s,p)&&q->safe(s,p)));
        if(!ok)continue;
        legal.push_back(i);
        for(int k=0;k<4;++k){
          int v=oracle[k].answer(used,tray,cnt,i);
          for(int b:{0,1,3,5,1000000}){
            auto x=methods[k].first(s,p,b>10?64:1+int(gen()%m),b);
            if(!(x.lo<=v&&v<=x.hi))throw runtime_error("incorrect interval");
            if(b>10)require(x.lo==x.hi);
            else partial+=x.lo<x.hi;
          }
          ++actions;live+=v==(s.tray+s.n)/3;limited+=v>0&&v<(s.tray+s.n)/3;
        }
      }
      if(legal.empty())break;
      int i=legal[gen()%legal.size()],t=layout[i].t;
      used|=1<<i;cnt[t]=(cnt[t]+1)%3;tray+=1-3*(cnt[t]==0);
      s=q->step(s,q->order[i]);require(s.tray==tray);
    }
  }
  cout<<games<<" games "<<actions<<" first-action/cap queries "<<live<<" full "<<limited<<" short "
      <<partial<<" unresolved intermediate bounds, all verified\n";
}
