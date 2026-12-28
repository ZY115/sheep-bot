#include "guess.hpp"
#include "tree.hpp"
// Independent exhaustive checks on grouped multiset states. No assumptions
// about the order of a sequence, or about which subset reaches the board.
#include "gpu/flow.hpp"
#include <iostream>
using namespace lane;
namespace {
constexpr int colors=5;
using Counts=std::array<int,colors>;

int largest(Counts& held,Counts& todo,int occupied,int k=0){
  if(k==colors)return occupied;
  int best=occupied;
  int after=held[k];
  for(int i=0;i<=todo[k];i++){
    best=std::max(best,largest(held,todo,occupied-held[k]+after,k+1));
    after=after==2?0:after+1;
  }
  return best;
}

bool canClear(Counts& held,Counts& todo,int occupied,int next){
  if(held[next]==2)return true;
  if(occupied+1==CAP)return false;
  --todo[next];++held[next];
  bool found=false;
  for(int i=0;i<colors&&!found;i++)if(todo[i])found=canClear(held,todo,occupied+1,i);
  --held[next];++todo[next];
  return found;
}
template<class F>
void enumerate(int max,int room,Counts& c,F&& f,int i=0){
  if(i==colors){f();return;}
  for(c[i]=0;c[i]<=max&&c[i]<=room;c[i]++)enumerate(max,room-c[i],c,f,i+1);
}
}
int main(){
  Counts tray{},actions{};
  long long checked=0,safe=0,exist=0,clears=0;
  enumerate(2,CAP-1,tray,[&]{
    Stats q{};View v;
    q.types=colors;
    for(int i=0;i<colors;i++){
      q.held[i]=tray[i];q.slot+=tray[i];
      v.bar.insert(v.bar.end(),tray[i],i);
    }
    enumerate(12,12,actions,[&]{
      v.type.clear();
      for(int i=0;i<colors;i++){
        q.free[i]=actions[i];
        v.type.insert(v.type.end(),actions[i],i);
      }
      if(v.type.empty())return;
      std::vector<int> line(v.type.size()-1);
      std::iota(line.begin(),line.end(),0);
      bool test=Flow::robust(v,line,int(line.size()));
      if(test!=(largest(tray,actions,q.slot)<CAP))throw std::logic_error("subset mismatch");
      checked++;safe+=test;
      for(int t=0;t<colors;++t)if(actions[t]){
        bool expected=canClear(tray,actions,q.slot,t);
        if(Flow::exit(q,t)!=expected)throw std::logic_error("certificate mismatch");
        exist++;clears+=expected;
      }
    });
  });
  std::cout<<safe<<" safe of "<<checked<<" partial deliveries, "<<clears<<" of "<<exist<<" have a visible exit\n";
}
