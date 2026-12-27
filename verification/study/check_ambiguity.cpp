// Independent order and observation-tree reference. Every geometric
// realization is enumerated as a permutation with the same visible cells.
// The reference never uses Uncertain::square, light, can or the memoizer.
#include "screen.hpp"
#include "gpu/ambiguity.hpp"
#include <map>
#include <set>
#include <random>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace sheep;
using BoardSet=std::vector<std::vector<int>>;
void require(bool b){if(!b)throw std::runtime_error("failed hidden order crosscheck");}
struct Test {
  int n,colors=5;
  bool surface=false;
  View v;
  std::vector<std::vector<unsigned long long>> masks;
  long long orders=0,nodes=0;
  void sample(std::mt19937& r){
    v=View{};
    std::vector<Pos> pos{{4,0,8},{0,0,7},{4,4,6}};
    int m=3+r()%5;
    for(int j=3;j<m;++j){
      int x=int(r()%6)*4-4,y=int(r()%5)*4-4;
      if(r()%3==0){x+=r()%3;y+=r()%3;}
      pos.push_back({x,y,7-j});
    }
    std::set<std::pair<int,int>> covered;
    for(auto p:pos){
      int visible=0;
      for(int x=0;x<8;++x)for(int y=0;y<8;++y)visible+=covered.emplace(p.x+x,p.y+y).second;
      if(visible){
        v.pos.push_back(p);v.type.push_back(r()%colors);v.pile.push_back(0);
        v.lit.push_back(visible==64);
      }
    }
    n=int(v.pos.size());
    int counts[6]{},size=int(r()%7);
    while(size>0){
      int t=r()%colors;
      if(counts[t]>=2)continue;
      ++counts[t];v.bar.push_back(t);--size;
    }
    masks.assign(n,std::vector<unsigned long long>(n));
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(i!=j){
      auto a=v.pos[i],b=v.pos[j];
      for(int x=0;x<8;++x)for(int y=0;y<8;++y)
        if(a.x+x>=b.x&&a.x+x<b.x+8&&a.y+y>=b.y&&a.y+y<b.y+8)masks[i][j]|=1ull<<(x+8*y);
    }
  }
  BoardSet generate(){
    std::vector<unsigned long long> covered(n);
    for(int j=0;j<n;++j)for(int i=0;i<j;++i)covered[j]|=masks[j][i];
    std::vector<int> p(n);std::iota(p.begin(),p.end(),0);
    std::set<std::vector<int>> out;
    do{
      ++orders;
      std::vector<int> blockers(n);
      bool valid=true;
      for(int j=0;j<n&&valid;++j){
        unsigned long long c=0;
        for(int i=0;i<j;++i)if(masks[p[j]][p[i]]){
          c|=masks[p[j]][p[i]];
          blockers[p[j]]|=1<<p[i];
        }
        valid=c==covered[p[j]];
      }
      if(valid)out.insert(blockers);
    }while(std::next_permutation(p.begin(),p.end()));
    return {out.begin(),out.end()};
  }
  // The policy sees the entire current set of bright positions after
  // one click. Equal sets must be given one common continuation.
  int play(int used,const BoardSet& boards,std::vector<int> hand,int left){
    ++nodes;
    std::map<std::pair<int,std::vector<unsigned long long>>,BoardSet> pieces;
    for(auto& b:boards){
      int bright=0;
      for(int i=0;i<n;++i)if(!(b[i]&~used)&&!(used&(1<<i)))bright|=1<<i;
      std::vector<unsigned long long> view;
      if(surface){
        view.resize(n);
        for(int i=0;i<n;++i)if(!(used&(1<<i)))
          for(int j=0;j<n;++j)if(!(used&(1<<j))&&(b[i]&(1<<j)))view[i]|=masks[i][j];
      }
      pieces[{bright,view}].push_back(b);
    }
    int floor=left;
    for(auto& [info,where]:pieces){
      int bright=info.first;
      int best=0;
      for(int i=0;i<n&&best<floor;++i)if(bright&(1<<i)){
        int h=take(i,used,where,hand,left);
        best=std::max(best,h);
      }
      floor=std::min(floor,best);
    }
    return floor;
  }
  int take(int i,int used,const BoardSet& group,std::vector<int> hand,int left){
    int t=v.type[i];
    bool hit=std::count(hand.begin(),hand.end(),t)==2;
    if(hit)std::erase(hand,t);
    else if(hand.size()>=6)return -1;
    else hand.push_back(t);
    if(left==int(hit))return left;
    return int(hit)+play(used|(1<<i),group,hand,left-hit);
  }
  std::vector<int> bar(){return {v.bar.begin(),v.bar.end()};}
};
#ifndef JUST_AMBIGUITY_TEST_DATA
int main(int argc,char** argv){
  std::mt19937 r(581702839);
  int rounds=argc>1?std::stoi(argv[1]):12000;
  Test t;
  long long graphs=0,actions=0,tests=0,gaps=0,branched=0,cases=0,uncertain=0;
  long long lifted=0,remaining=0;
  for(int q=0;q<rounds;++q){
    t.sample(r);
    BoardSet boards=t.generate();
    lane::Uncertain u{};
    bool prepared=u.prepare(t.v,4);
    if(u.edges>=4&&!prepared)continue;
    require(prepared==(boards.size()>1));
    if(!prepared)continue;
    ++cases;
    graphs+=boards.size();
    require(int(boards.size())==u.worlds);
    BoardSet computed;
    for(int i=0;i<u.worlds;++i)computed.emplace_back(u.g[i].above,u.g[i].above+t.n);
    std::sort(computed.begin(),computed.end());
    require(computed==boards);
    if(boards.size()>2)++uncertain;
    auto fine=u;
    fine.surface=true;
    u.left=fine.left=1000000;
    for(int i=0;i<t.n;++i)if(t.v.lit[i]){
      ++actions;
      const int value=t.take(i,0,boards,t.bar(),4);
      t.surface=true;
      const int area=t.take(i,0,boards,t.bar(),4);
      t.surface=false;
      int separate=4;
      for(auto& b:boards)separate=std::min(separate,t.take(i,0,{b},t.bar(),4));
      require(value<=area&&area<=separate);
      lifted+=area>value;
      remaining+=area<separate;
      if((value<separate&&gaps<1)||(area<separate&&remaining<=2)){
        std::cout<<"example "<<q<<" first "<<i<<" conservative "<<value<<" surface "<<area<<" separate "<<separate<<" hand";
        for(int h:t.v.bar)std::cout<<' '<<h;
        std::cout<<"\n";
        for(int k=0;k<t.n;++k){
          auto p=t.v.pos[k];
          std::cout<<k<<' '<<p.x<<' '<<p.y<<' '<<p.z<<' '<<t.v.type[k]<<' '<<int(t.v.lit[k])<<"\n";
        }
        std::cout<<std::flush;
      }
      gaps+=value<separate;
      for(int d=1;d<=4;++d){
        bool pred=u.permits(i,(1u<<u.worlds)-1,d);
        require(pred==(value>=d));
        require(fine.permits(i,(1u<<u.worlds)-1,d)==(area>=d));
        bool each=true;
        for(int j=0;j<u.worlds&&each;++j)each=u.permits(i,1u<<j,d);
        require(each==(separate>=d));
        ++tests;
      }
      require(!u.exceeded&&!fine.exceeded);
      if(value>=1)++branched;
    }
  }
  std::cout<<"trials "<<rounds<<" orders "<<t.orders<<" ambiguous "<<cases<<" multi "<<uncertain
           <<" graphs "<<graphs<<" picks "<<actions<<" horizon_checks "<<tests<<" positive "<<branched
           <<" optimistic "<<gaps<<" lifted "<<lifted<<" unresolved "<<remaining<<" states "<<t.nodes<<"\n";
}
#endif
