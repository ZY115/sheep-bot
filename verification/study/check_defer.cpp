// Exhaustive continuation audit on synthetic DAGs and unit checks on
// the public selector. This test is not linked into either playing engine.
#include "screen.hpp"
#include "gpu/defer.hpp"
#include "gpu/trail.hpp"
#include <iostream>
#include <random>
#include <numeric>
#include <array>
using namespace sheep;
using std::vector;
namespace {
void require(bool ok){if(!ok)throw std::runtime_error("postponement check failed");}
struct Option{int tile;};
int tests=0,plans=0;
void examples(){
  for(int hits=1;hits<=3;++hits)
  for(int others=0;others<=1;++others)
  for(int bright=1;bright<=4;++bright)
  for(int pile=0;pile<=bright;++pile)
  for(int dark=0;dark<4;++dark){
    View v;v.bar={0,0,1,1,2};
    int z=0;
    vector<Option>rank;
    auto add=[&](int t,int stack){
      v.pos.push_back({8*(z%7),16*(z/7),2});
      rank.push_back({z++});
      v.lit.push_back(true);v.type.push_back(t);v.pile.push_back(stack);
    };
    for(int i=0;i<hits;++i)add(0,0);
    if(others)add(1,0);
    for(int i=1;i<=bright;++i)add(2,i==pile?3:0);
    add(3,0);add(4,0);
    for(int t=0;t<2;++t)if(dark&(1<<t)){
      auto ref=v.pos[z-2+t];v.pos.push_back({ref.x,ref.y+4,1});
      v.lit.push_back(false);v.pile.push_back(0);v.type.push_back(t);
    }
    for(int flags=0;flags<64;++flags){
      if(flags&&!(flags&3))continue;
      lane::Defer d;d.flags=flags;
      lane::Frontier::Set both=0;
      int got=d.nominate(v,12,rank,both);
      bool ok=(flags&1)&&bright>=2&&!others&&(!(flags&4)||!(dark&2))
              &&(!(flags&8)||pile)&&(!(flags&16)||(hits==1&&!(dark&1)));
      ++tests;
      require((got>=0)==ok);
      if(!ok){require(!both);continue;}
      ++plans;
      require(v.type[got]==2&&(!pile||v.pile[got]>0));
      require(std::popcount(both)==2&&bool(both&lane::Frontier::bit(got)));
      int other=std::countr_zero(both^lane::Frontier::bit(got));
      require(v.lit[other]&&v.type[other]==2);
      lane::Trail history;
      history.begin(v,2);
      history.commit(v,got,both);
      View u=v;
      require(!history.resume(u));
      history.begin(v,2);
      history.commit(v,got,both);
      u.past.push_back(v.pos[got]);u.pastType.push_back(2);
      u.bar.push_back(2);
      u.lit[got]=false;
      require(history.resume(u)&&history.follow(u,rank)==other);
      u.past.push_back(v.pos[other]);u.pastType.push_back(2);
      require(!history.resume(u));
    }
  }
}
constexpr int N=15,Full=(1<<N)-1;
int label[N],pred[N],order[N];
long long states=0,solved=0,hits=0,blocked=0,fatal=0;
struct TrialState{
  int best=-2,total=0;
  std::array<int,4> bar{};
};
TrialState mem[1<<N];
bool solve(int mask){
  TrialState& s=mem[mask];
  if(s.best!=-2)return s.best>=0;
  s.best=-1;
  for(int a=mask;a;a&=a-1){
    int& k=s.bar[label[std::countr_zero(unsigned(a))]];
    k=(k+1)%3;
  }
  for(int k:s.bar)s.total+=k;
  if(s.total>=7)return false;
  ++states;
  if(mask==Full){s.best=N;return true;}
  for(int i=0;i<N;++i)if(!(mask>>i&1)&&!(pred[i]&~mask)&&solve(mask|1<<i))s.best=i;
  if(s.best<0)return false;
  ++solved;
  // Materialize one winning witness after the mask.
  int n=0;
  for(int m=mask;m!=Full;){
    int i=mem[m].best;
    require(i>=0&&i<N&&!(pred[i]&~m));
    order[n++]=i;m|=1<<i;
  }
  for(int j=0;j<n;++j){
    int x=order[j],t=label[x];
    if((pred[x]&~mask)||s.bar[t]!=2)continue;
    ++hits;
    int first=-1,m=mask;
    bool full=false;
    for(int k=0;k<j;++k){
      if(label[order[k]]==t&&first<0)first=k;
      m|=1<<order[k];
      full|=mem[m].total==6&&mem[m].bar[t]!=2;
    }
    std::array<int,4> hand=s.bar;
    --hand[t];--hand[t];
    int size=s.total-2;
    bool failed=false;
    for(int k=0;k<j;++k){
      auto& count=hand[label[order[k]]];
      ++count;++size;
      if(count==3){count=0;size-=3;}
      if(size==7){failed=true;break;}
    }
    require(failed==full);
    blocked+=failed;
    if(mem[mask|1<<x].best>=0)continue;
    ++fatal;
    require(first>=0&&failed);
    bool needed=false;
    for(int k=first+1;k<j;++k)needed|=pred[order[k]]>>order[first]&1;
    require(needed);
  }
  return true;
}
}
int main(){
  examples();
  std::mt19937 gen(371811);
  int roots=0;
  for(int trial=0;trial<14000;++trial){
    std::fill_n(mem,1<<N,TrialState{});
    for(int i=0;i<N;++i){
      label[i]=(i/3)%4;pred[i]=0;
      for(int j=0;j<i;++j)if(gen()%100<unsigned(9+trial%23))pred[i]|=1<<j;
    }
    std::shuffle(label,label+N,gen);
    roots+=solve(0);
  }
  require(fatal>0);
  std::cout<<"checks "<<tests<<" commitments "<<plans<<" roots "<<roots<<" states "<<states
           <<" solvable "<<solved<<" hits "<<hits<<" rotation_fails "<<blocked<<" fatal "<<fatal<<"\n";
}
