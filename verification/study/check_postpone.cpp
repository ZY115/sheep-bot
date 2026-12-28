// Build against the unmodified solver plus the one independent rule.
// Enumerate all balanced AABBC positions with a lone A and a nine-tile pile.
#include "tree.hpp"
#include "variants.hpp"
#include "postpone.hpp"
#include <iostream>
using namespace sheep;
bool possible(const std::string& line){
  int count[4]={2,2,1,0},n=5;
  for(char c:line){
    if(++count[c-'A']==3)count[c-'A']=0,n-=2;
    else if(++n==7)return false;
  }
  return n==0;
}
bool replay(const std::string& pile,int side){
  int slots=5,bar[8]={0,0,1,1,2};
  for(int j=0;j<10;++j){
    const int t=j==side?0:pile[j-(j>side)]-'A';
    insertBar(bar,slots,t);if(slots>=CAP)return false;
  }
  return !slots;
}
// The decision has access only to the top symbol, current slot counts,
// and the reserve. No query to the next hidden symbol is permitted.
bool useTop(int top,const int* count,int occupied){
  return occupied<CAP-1||count[top]==2;
}
bool online(const std::string& pile){
  int held[4]={2,2,1,0},n=5;
  size_t cursor=0;
  bool side=true;
  while(cursor<pile.size()||side){
    int t=0;
    if(cursor<pile.size()&&useTop(pile[cursor]-'A',held,n)){
      t=pile[cursor++]-'A';
    }else if(side)side=false;
    else return false;
    if(++held[t]==3)held[t]=0,n-=2;
    else if(++n==CAP)return false;
  }
  return n==0;
}
int main(){
  if(postpone::Choice::config!=1)return 1;
  std::string pile="DACDBCDAA";
  if(possible('A'+pile)||!possible("DACDBACDAA"))return 2;
  Guess g;
  g.b.pos.push_back({0,16,1});
  for(int i=0;i<9;i++)g.b.pos.push_back({24,65-i,9-i});
  g.b.build();
  g.blind=g.uncertain=true;
  g.s.type.assign(10,UNKNOWN);g.s.gone.assign(10,0);
  g.lit.assign(10,0);g.lit[0]=g.lit[1]=1;
  g.s.type[0]=0;g.s.type[1]=3;g.s.bar={0,0,1,1,2};
  for(int t:g.s.bar)g.s.used[t]++;
  Budget b;b.most=12;b.rollouts=240;b.hard=10;b.blindMode=true;
  Policy p=Policy::tuned();
  auto actions=candidates(g,4,p,b);
  if(actions.size()!=1||actions[0].tile!=0)return 3;
  std::vector<Guess> games={g};
  std::vector<Dealer> table;
  auto c=search(games,4,p,nullptr,b,false,0,nullptr,&table);
  if(c.size()!=1||c[0].tile!=0)return 4;
  postpone::Choice changed;
  changed.save(games,c[0],b,false);
  auto line=ahead(games,table,c[0],4,p,nullptr,b,Road{});
  if(line!=std::vector<int>{1,0})return 5;
  if(!changed.revise(line)||line!=std::vector<int>{1})return 6;
  for(int test=0;test<6;++test){
    auto copy=g;auto option=c.front();
    if(test==0)copy.s.bar.push_back(3);
    if(test==1)copy.s.moves=1;
    if(test==2)copy.s.held=1;
    if(test==3)option.routeMoves=0;
    if(test==4)copy.lit[1]=0;
    postpone::Choice q;
    q.save({copy},option,b,test==5);
    std::vector<int> a={0,1};
    if(q.revise(a))return 7;
  }
  std::sort(pile.begin(),pile.end());
  int seen=0,immediate=0,flexible=0,publicWins=0;
  do{
    if(pile[0]!='D')continue;
    ++seen;
    bool can=false;
    for(int j=0;j<=9;++j){
      std::string order=pile;
      order.insert(j,"A");
      bool win=possible(order);
      if(win!=replay(pile,j))return 8;
      if(!j)immediate+=win;
      else can|=win;
    }
    if(possible('A'+pile)&&!can)return 9;
    if(online(pile)!=can)return 11;
    publicWins+=online(pile);
    flexible+=can;
  }while(std::next_permutation(pile.begin(),pile.end()));
  std::cout<<seen<<" piles, "<<immediate<<" with the side A first, "<<flexible
           <<" have a solution after D first, "<<publicWins<<" solved online\n";
  return flexible>immediate?0:10;
}
