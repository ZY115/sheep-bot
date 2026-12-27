// Verify the plan through changing public arrays. Keep original physical
// indices out of the commitment. They are used by the referee only.
#include "screen.hpp"
#include "gpu/tight.hpp"
#include "gpu/trail.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
using namespace lane;
using Bit=Frontier::Set;
struct Option {int tile;};
void require(bool v){if(!v)throw std::logic_error("continuation audit");}
int main(){
  std::mt19937 r(2395741);
  int total=0,steps=0,missing=0;
  for(int test=0;test<100000;++test){
    Frontier f;
    f.size=int(r()%12)+2;f.occupied=int(r()%3)+3;
    int colors=4+r()%5;
    View v;
    for(int j=0;j<f.occupied;){
      int t=r()%colors;
      if(f.bar[t]==2)continue;
      ++f.bar[t];v.bar.push_back(t);++j;
    }
    for(int i=0;i<f.size;++i){
      Bit parents=0;
      for(int j=0;j<i;++j)if(r()%6==0)parents|=Frontier::bit(j);
      f.add(i,r()%colors,parents);
      v.type.push_back(f.suit[i]);v.pos.push_back({(i%7)*8,(i/7)*8,0});
      v.lit.push_back(parents==0);
    }
    for(int t:v.bar){
      v.past.push_back({32,24,-10});v.pastType.push_back(t);
    }
    Tight q;
    if(!q.inspect(f,3))continue;
    for(Bit b=q.best;b;b&=b-1){
      int i=Frontier::firstBit(b);Bit goal=q.route[i];
      require((goal&Frontier::bit(i))&&Frontier::count(goal)==7-f.occupied);
      Trail z;z.begin(v,9);z.commit(v,i,goal);
      View w=v;
      Bit used=0;
      ++total;
      auto state=f.bar;
      int tray[K]{};
      std::copy_n(state,K,tray);
      for(;;){
        require((f.closure[i]&~used)==Frontier::bit(i));
        require(goal&Frontier::bit(i));
        used|=Frontier::bit(i);++steps;
        int t=f.suit[i];
        bool hit=++tray[t]==3;
        require(hit==(used==goal));
        if(hit)break;
        w.bar.push_back(t);
        w.past.insert(w.past.begin(),v.pos[i]);w.pastType.insert(w.pastType.begin(),t);
        auto restart=z;require(!restart.resume(v));
        auto altered=w;altered.past.front().x+=1;
        auto fail=z;require(!fail.resume(altered));
        require(z.resume(w));
        std::vector<int> order;
        for(int h=0;h<f.size;++h)if(!(used&Frontier::bit(h)))order.push_back(h);
        std::shuffle(order.begin(),order.end(),r);
        w.pos.clear();w.lit.clear();w.type.clear();
        std::vector<Option> rank;
        for(int h:order){
          bool lit=(f.closure[h]&~used)==Frontier::bit(h);
          if(lit)rank.push_back({int(w.pos.size())});
          w.pos.push_back(v.pos[h]);w.type.push_back(v.type[h]);w.lit.push_back(lit);
        }
        auto conflict=w;std::fill(conflict.lit.begin(),conflict.lit.end(),0);
        auto cancel=z;require(cancel.follow(conflict,rank)<0&&cancel.pending.empty());++missing;
        int next=z.follow(w,rank);
        require(next>=0&&w.lit[next]);
        i=order[next];
      }
      require(z.pending.empty());
      auto expired=v;
      for(int k=0;k<9;++k){expired.past.push_back({0,0,0});expired.pastType.push_back(0);}
      require(!z.resume(expired));
    }
  }
  std::cout<<total<<" verified closures "<<steps<<" legal taps "<<missing
           <<" missing, reset, mismatch and reorder checks\n";
}
