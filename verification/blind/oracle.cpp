// 离线检验器。只对公开生成、具有完整真值的样本寻找证据，不能被真机调用。
// 每次只展开下一组三消所需的牌及其上方所有挡牌。其余点击可以推迟到三消之后。
#include <bitset>
#include <cassert>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <chrono>
#include "screen.hpp"
using namespace sheep;
using Mask=std::bitset<MAXN>;
using Counts=std::array<int,MAXT>;
using Clock=std::chrono::steady_clock;

struct Proof {
  const Level& level;
  std::vector<Mask> needs;
  std::vector<int> top;
  std::unordered_set<Mask> visited;
  std::vector<int> path;
  int limit,variant,depth=0;
  bool exhausted=false;
  explicit Proof(const Level& b,int cap,int v=0):level(b),needs(b.b.n),top(b.b.n),limit(cap),variant(v) {
    std::iota(top.begin(),top.end(),0);
    std::stable_sort(top.begin(),top.end(),[&](int a,int c){return b.b.pos[a].z>b.b.pos[c].z;});
    for(int i:top){
      for(int j:b.b.above[i]){assert(needs[j][j]);needs[i]|=needs[j];}
      needs[i].set(i);
    }
  }
  struct Move { Mask take;int score; };
  bool dfs(Mask left,int size,const Counts& bar,int slots){
    depth=std::max(depth,level.b.n-size);
    if(!size)return !slots;
    if(int(visited.size())>=limit){exhausted=true;return false;}
    if(!visited.emplace(left).second)return false;
    const int room=CAP-slots;
    std::array<std::vector<int>,MAXT> ready;
    for(int i:top)if(left[i] && int((needs[i]&left).count())<=room)ready[level.type[i]].push_back(i);
    std::vector<Move> actions;
    for(int t=0;t<MAXT;t++){
      const auto& g=ready[t];
      int n=int(g.size()),want=3-bar[t];
      if(want>room || n<want)continue;
      auto add=[&](const Mask& take){
        const int k=int(take.count());if(k>room)return;
        int score=-1200*(k-want)+bar[t]*260;
        Counts cnt=bar;
        for(int j=0;j<MAXN;j+=64){
          if(j>=level.b.n)break;
          uint64_t part=((take>>j)&Mask(~uint64_t(0))).to_ullong();
          for(;part;part&=part-1){
            int i=j+__builtin_ctzll(part);
            const int u=level.type[i];
            if(++cnt[u]>=(t==u?4:3))return;
            int gain=0;
            for(int l:level.b.under[i])if(!take[l] && (needs[l]&left&~take).count()==1)++gain;
            int h=level.b.height[i];
            score+=(variant%3==1?0:7)*h+gain*(variant%3==2?30:109);
            if(variant)score+=int(((i+37u)*316722101u*(variant*6901u+13u))>>25);
          }
        }
        actions.push_back({take,score});
      };
      for(int i=0;i<=n-want;i++){
        auto x=needs[g[i]]&left;
        if(want==1){add(x);continue;}
        for(int j=i+1;j<=n-want+1;j++){
          auto y=x|(needs[g[j]]&left);
          if(want==2){add(y);continue;}
          if(int(y.count())>room)continue;
          for(int l=j+1;l<n;l++)add(y|(needs[g[l]]&left));
        }
      }
    }
    std::sort(actions.begin(),actions.end(),[](auto& a,auto& b){return a.score>b.score;});
    for(const auto& a:actions){
      int k=slots;Counts cnt=bar;
      const size_t before=path.size();
      for(int i:top)if(a.take[i]){
        path.push_back(i);int& c=cnt[level.type[i]];
        ++k;if(++c==3){c=0;k-=3;}
        assert(k<CAP);
      }
      if(dfs(left&~a.take,size-int(a.take.count()),cnt,k))return true;
      path.resize(before);
      if(exhausted)return false;
    }
    return false;
  }
  bool solve(){
    Mask left;
    for(int i:top)left.set(i);
    return dfs(left,level.b.n,Counts{},0);
  }
  // 另按原始坐标逐步验证，独立于预处理的阻挡关系、搜索打分和消除宏。
  void validate()const{
    std::vector<bool> gone(level.b.n);
    Counts cnt{};int slot=0;
    assert(path.size()==gone.size());
    for(int i:path){
      const auto& p=level.b.pos.at(i);assert(!gone.at(i));
      for(int j=0;j<level.b.n;j++)if(!gone[j]){
        const auto& q=level.b.pos.at(j);
        assert(q.z<=p.z || std::abs(q.x-p.x)>=8 || std::abs(q.y-p.y)>=8);
      }
      gone[i]=true;
      int& n=cnt[level.type[i]];
      ++slot;
      if(++n==3){n=0;slot-=3;}
      assert(slot<7);
    }
    assert(slot==0);
  }
};
int main(int argc,char** argv){
  if(argc!=7)return 2;
  std::ifstream ids(argv[2]);std::vector<int> cases;int i;
  while(ids>>i)cases.push_back(i);
  std::ofstream report(argv[3]);if(!report || cases.empty())return 3;
  report<<"case,n,status,states,best,path\n";
  std::mutex mu;
  share(atoi(argv[5]),int(cases.size()),[&](int ix){
    int id=cases[ix];Level l;
    std::ifstream file(std::string(argv[1])+"/"+std::to_string(id)+".txt");Pos p;int t;
    while(file>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
    assert(file.eof() && !l.type.empty() && l.type.size()<=MAXN);l.b.build();
    Proof check(l,atoi(argv[4]),atoi(argv[6]));
    bool won=check.solve();
    if(won)check.validate();
    std::lock_guard<std::mutex> lock(mu);
    report<<id<<','<<l.b.n<<','<<(won?"path":check.exhausted?"unknown":"no")<<','<<check.visited.size()<<','<<check.depth<<',';
    for(int j:check.path)report<<j<<' ';
    report<<'\n';report.flush();
  });
}

