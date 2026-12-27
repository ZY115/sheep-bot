#define JUST_AMBIGUITY_TEST_DATA
#include "check_ambiguity.cpp"
#include "gpu/cover_odds.hpp"
using lane::CoverOdds;

struct Direct : Test {
  int factor=1,depth=1,ambiguous=0;
  int prior(const std::vector<int>& blockers)const{
    int inversions=0;
    for(int i=0;i<n;++i)
      for(int k=i+1;k<n;++k)inversions+=(blockers[i]>>k)&1;
    int value=1;
    for(int t=inversions;t<ambiguous;++t)value*=factor;
    return value;
  }
  int solve(int used,const BoardSet& boards,std::vector<int> hand,int need){
    ++nodes;
    if(!need)return 0;
    // Encode the observation independently for each full order, then
    // partition them. No caching or closure/schedule shortcuts here.
    using Obs=std::vector<unsigned long long>;
    std::map<Obs,BoardSet> partition;
    for(auto& board:boards){
      Obs seen(n,0);
      for(int i=0;i<n;++i)if(!(used&(1<<i))){
        unsigned long long mask=0;
        for(int j=0;j<n;++j)if((board[i]&(1<<j))&&!(used&(1<<j)))mask|=masks[i][j];
        seen[i]=surface?~mask:mask?0ull:~0ull;
      }
      partition[seen].push_back(board);
    }
    int sum=0;
    for(auto& [obs,source]:partition){
      int best=0;
      for(int i=0;i<n;++i)if(obs[i]==~0ull)
        best=std::max(best,pick(i,used,source,hand,need));
      sum+=best;
    }
    return sum;
  }
  int pick(int i,int used,const BoardSet& boards,std::vector<int> hand,int need){
    int t=v.type[i],points=0;
    if(std::count(hand.begin(),hand.end(),t)==2){
      for(const auto& g:boards)points+=prior(g);
      std::erase(hand,t);--need;
    }else{
      if(hand.size()>=6)return -1;
      hand.push_back(t);
    }
    return points+solve(used|(1<<i),boards,hand,need);
  }
};

void pairedExample(){
  // Deliberately stronger information than the online engine has.
  // Supply the two possible orders, including positions and identities
  // that would not be visible at the decision. This is a proof fixture.
  for(int prior:{1,2,4,8})for(bool surface:{false,true}){
    CoverOdds trial;
    trial.n=7;trial.all=127;trial.lit=3;trial.slots=5;
    trial.held[0]=2;trial.held[1]=2;trial.held[2]=1;
    int colors[7]={2,3,0,3,3,1,2};
    trial.edges=2;trial.worlds=2;trial.vary=60;
    Pos pos[7]={{4,8,4},{12,8,4},{0,8,3},{4,12,2},{12,12,3},{16,8,2},{0,8,1}};
    for(int i=0;i<7;++i){
      trial.points[i]=pos[i];trial.kind[i]=colors[i];trial.suits[colors[i]]|=1ull<<i;
    }
    for(int w=0;w<2;++w){
      if(w)for(int i=2;i<6;++i)pos[i].z=5-pos[i].z;
      for(int i=0;i<7;++i)for(int j=0;j<7;++j){
        if(pos[j].z>pos[i].z&&Board::overlap(pos[i],pos[j]))trial.g[w].above[i]|=1ull<<j;
      }
    }
    trial.begin(prior,4,10000,surface);
    require(trial.indistinguishable(0,0,1));
    require(trial.score(0)==4*prior*prior);
    require(trial.score(1)==4);
    require(!trial.permits(0,3,1)&&!trial.permits(1,3,1));
    require(trial.permits(0,1,4)&&trial.permits(1,2,4));
    require(!trial.exceeded);
  }
}

int main(int argc,char** argv){
  pairedExample();
  std::mt19937 r(7308561);
  int rounds=argc>1?std::stoi(argv[1]):16000;
  Direct env;
  long long cases=0,picks=0,tests=0,unreal=0,imagine=0,observe=0;
  for(int k=0;k<rounds;++k){
    env.sample(r);
    CoverOdds setup{};
    if(!setup.prepare(env.v,4))continue;
    ++cases;
    env.ambiguous=setup.edges;
    auto boards=env.generate();
    int horizon=1+int(r()%4),factor=1+int(r()%16);
    for(int i=0;i<env.n;++i)if(env.v.lit[i]){
      ++picks;
      int last=0;
      for(bool detail:{false,true}){
        auto tree=setup;
        tree.begin(factor,horizon,100000,detail);
        env.surface=detail;env.factor=factor;
        int got=tree.score(i);
        int truth=env.pick(i,0,boards,env.bar(),horizon);
        require(!tree.exceeded&&got==truth);
        ++tests;
        if(!detail){last=got;continue;}
        require(got>=last);
        observe+=got>last;
        if(got<0)continue;
        int separate=0;
        for(auto& b:boards)separate+=env.pick(i,0,{b},env.bar(),horizon);
        require(separate>=got);
        unreal+=separate>got;
        imagine+=separate>last;
      }
    }
  }
  std::cout<<"trials "<<rounds<<" eligible "<<cases<<" permutations "<<env.orders
           <<" actions "<<picks<<" tests "<<tests<<" states "<<env.nodes
           <<" clairvoyance_vs_lit "<<imagine<<" vs_area "<<unreal
           <<" area_improved "<<observe<<"\n";
}
