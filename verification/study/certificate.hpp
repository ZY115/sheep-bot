// Post-hoc only. Contains no search, screen or solver headers.
// Input: one complete offline deal and a trajectory of accepted taps.
// Reachability for that exact prefix, not optimal play under uncertainty.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>
namespace certificate {
constexpr int N=320,K=32,W=N/64;
using namespace std;
inline void require(bool ok){if(!ok)throw runtime_error("invalid proof or input");}

struct Set {
  uint64_t w[W]{};
  void add(int i){w[i/64]|=1ull<<(i%64);}
  bool has(int i)const{return (w[i/64]>>(i%64))&1;}
  void drop(int i){w[i/64]&=~(1ull<<(i%64));}
  bool operator==(const Set& o)const=default;
  Set operator&(const Set& y) const {
    Set s;for(int i=0;i<W;++i)s.w[i]=w[i]&y.w[i];return s;
  }
  Set operator|(const Set& y) const {
    Set s;for(int i=0;i<W;++i)s.w[i]=w[i]|y.w[i];return s;
  }
  int count()const{int n=0;for(uint64_t x:w)n+=popcount(x);return n;}
  template<class F> void each(F f)const{
    for(int k=0;k<W;++k)for(uint64_t x=w[k];x;x&=x-1)f(64*k+countr_zero(x));
  }
};
struct Hash {
  size_t operator()(const Set& s)const{
    uint64_t x=0x9e3779b97f4a7c15ull;
    for(uint64_t v:s.w)x=(rotl(x,11)^v)*0xd1b54a32d192ed03ull;
    return x^(x>>29);
  }
};
struct Tile {int x,y,z,t;};
struct State {
  Set rem;int n=0,tray=0;
  array<unsigned char,K> counts{};
  void take(int i,int t){
    rem.drop(i);--n;++tray;
    if(++counts[t]==3){counts[t]=0;tray-=3;}
  }
};
enum Status { Unknown=-1, Dead=0, Live=1 };

struct Judge {
  int n=0,kind[N]{},id[N]{},order[N]{},load[N]{};
  Set above[N]{},deps[N]{},color[K]{};
  State start{};
  // Exact matched keys only. 0 is exhausted, i+1 starts a full verified suffix.
  unordered_map<Set,short,Hash> memo;
  int64_t nodes=0,queries=0,relocated=0,verified=0;
  int budget=0;
  struct Turn {Set used;int score;};
  vector<Turn> pool[N/3+1];

  explicit Judge(const vector<Tile>& input,int capacity=2048){
    n=int(input.size());require(n>0&&n%3==0&&n<=N);
    for(int i=0;i<n;++i)id[i]=i;
    stable_sort(id,id+n,[&](int a,int b){return input[a].z>input[b].z;});
    for(int i=0;i<n;++i){
      order[id[i]]=i;
      auto a=input[id[i]];
      require(a.t>=0&&a.t<K);kind[i]=a.t;color[a.t].add(i);
      start.rem.add(i);deps[i].add(i);
      for(int j=0;j<i;++j){
        auto b=input[id[j]];
        if(a.z<b.z&&abs(a.x-b.x)<8&&abs(a.y-b.y)<8){
          above[i].add(j);deps[i]=deps[i]|deps[j];
        }
      }
      deps[i].each([&](int j){++load[j];});
    }
    for(const Set& x:color)require(x.count()%3==0);
    start.n=n;memo.reserve(capacity);
  }
  bool lit(const State& s,int i)const{
    return s.rem.has(i)&&(s.rem&above[i])==Set{};
  }
  bool safe(const State& s,int i)const{return s.tray<6||s.counts[kind[i]]==2;}
  State step(State s,int i)const{
    require(i>=0&&i<n&&lit(s,i)&&safe(s,i));s.take(i,kind[i]);return s;
  }
  // If a witness remains valid when i is moved to the front, the states
  // converge immediately after its old occurrence. Test every intervening bar.
  bool moveFirst(State s,int i){
    State base=s;
    s.take(i,kind[i]);
    while(base.rem.has(i)){
      const auto p=memo.find(base.rem);
      if(p==memo.end()||!p->second)return false;
      int j=p->second-1;
      if(j==i)break;
      base.take(j,kind[j]);s.take(j,kind[j]);
      if(s.tray>=7)return false;
    }
    ++relocated;return true;
  }
  // Keep all suffixes of every successful proof. The remaining set fixes
  // tray residues, so a cached suffix is valid for all ways of reaching it.
  void remember(State s,const vector<int>& path){
    require(int(path.size())==s.n);
    for(int i:path){
      auto r=memo.emplace(s.rem,short(i+1));require(r.first->second>0);
      s=step(s,i);
    }
    require(!s.n&&!s.tray);++verified;
  }
  // Independent direct-cover replay of a certificate; do not rely on deps.
  vector<int> witness(State s) const {
    vector<int> seq;
    while(s.n){
      int i=memo.at(s.rem)-1;s=step(s,i);seq.push_back(i);
    }
    require(!s.tray);return seq;
  }
  void releaseDead(){
    // A bounded allocation policy may forget proofs of failure, never invent one.
    if(memo.size()<500000)return;
    for(auto it=memo.begin();it!=memo.end();)if(!it->second)it=memo.erase(it);else ++it;
  }

  Status search(const State& s,int depth){
    if(!s.n){require(s.tray==0);return Live;}
    auto at=memo.find(s.rem);
    if(at!=memo.end())return at->second?Live:Dead;
    if(!budget)return Unknown;
    --budget;++nodes;
    vector<Turn>& v=pool[depth];
    expand(s,v);
    for(const auto& c:v){
      State nextState=s;
      c.used.each([&](int j){nextState.take(j,kind[j]);});
      Status found=search(nextState,depth+1);
      if(found==Unknown)return Unknown;
      if(found==Live){
        auto rem=s.rem;
        c.used.each([&](int j){
          auto a=memo.emplace(rem,short(j+1));require(a.first->second>0);rem.drop(j);
        });
        return Live;
      }
    }
    if(memo.size()<750000)memo.emplace(s.rem,0);
    return Dead;
  }
  void expand(const State& s,vector<Turn>& v){
    const int room=7-s.tray;
    int head[K]{},next[N];
    Set local[N];
    s.rem.each([&](int i){
      int t=kind[i];
      if(3-s.counts[t]>room)return;
      auto x=deps[i]&s.rem;
      if(x.count()>room)return;
      local[i]=x;next[i]=head[t];head[t]=i+1;
    });
    v.clear();
    for(int t=0;t<K;++t)if(head[t]){
      const int need=3-s.counts[t];
      auto offer=[&](Set used){
        const int m=used.count();
        if(m>room||(used&color[t]).count()!=need)return;
        int merit=0;
        bool other=false;
        auto cnt=s.counts;
        used.each([&](int j){
          merit+=min(30,load[j]);
          if(++cnt[kind[j]]==3&&kind[j]!=t)other=true;
        });
        // A different color completed earlier is covered by its own targets.
        if(!other)v.push_back({used,merit-180*m});
      };
      for(int a=head[t];a;a=next[a-1]){
        auto x=local[a-1];
        if(need==1){offer(x);continue;}
        for(int b=next[a-1];b;b=next[b-1]){
          auto y=x|local[b-1];
          if(need==2){offer(y);continue;}
          if(y.count()>room)continue;
          for(int c=next[b-1];c;c=next[c-1])offer(y|local[c-1]);
        }
      }
    }
    // Delay unrelated taps until the first clear. A solution therefore has
    // an equivalent prefix equal to a union of these ancestor closures.
    sort(v.begin(),v.end(),[](const Turn& a,const Turn& b){return a.score>b.score;});
  }
  // Positive proofs only. Expand the same exact next-clear closures but
  // retain diverse states at each equal number of clears. Pruned states give
  // no information about impossibility. Stop at a known suffix if possible.
  struct Link {
    State state;
    Set used;
    int parent,pressure;
  };
  int guide=0;
  int64_t expanded=0,bridges=0;
  bool beam(const State& initial,int width){
    vector<vector<Link>> levels;
    levels.reserve(N/3+2);
    levels.push_back({{initial,{},-1,0}});
    int depth=0;
    while(!levels.back().empty()){
      const auto& prev=levels.back();
      auto& layer=levels.emplace_back();
      ++depth;
      unordered_map<Set,int,Hash> seen;
      seen.reserve(12*width);
      for(int p=0;p<int(prev.size());++p){
        const auto& x=prev[p];
        auto& turns=pool[0];expand(x.state,turns);++expanded;
        for(auto& turn:turns){
          auto y=x.state;
          int effort=0;
          turn.used.each([&](int j){
            y.take(j,kind[j]);effort+=min(60,load[j]);
          });
          if(!seen.emplace(y.rem,1).second)continue;
          auto it=memo.find(y.rem);
          if(it!=memo.end()&&!it->second)continue;
          if(!y.n||it!=memo.end()){
            // Reconstruct in forward order and verify by single clicks.
            vector<Set> route{turn.used};
            for(int k=depth-1,i=p;k>=1;--k){
              route.push_back(levels[k][i].used);i=levels[k][i].parent;
            }
            vector<int> path;
            for(auto a=route.rbegin();a!=route.rend();++a)a->each([&](int j){path.push_back(j);});
            auto tail=witness(y);path.insert(path.end(),tail.begin(),tail.end());
            remember(initial,path);++bridges;
            return true;
          }
          layer.push_back({y,turn.used,p,x.pressure+effort});
        }
      }
      if(int(layer.size())>width){
        // Progress (covering-card load) versus occupied spaces. Two slopes
        // avoid excluding every slower clear that opens a useful tower.
        auto retain=[&](int l,int r,int gain){
          nth_element(layer.begin()+l,layer.begin()+r,layer.end(),[&](const Link& a,const Link& b){
            return a.pressure-gain*a.state.tray>b.pressure-gain*b.state.tray;
          });
        };
        if(width>=4)retain(0,width/2,160);
        retain(width>=4?width/2:0,width,44);
        layer.resize(width);
      }
    }
    return false;
  }
  Status solve(const State& s,int allowance){
    releaseDead();budget=allowance;++queries;
    Status f=search(s,0);
    if(f==Unknown&&guide&&allowance>0){
      int width=allowance>=5000?guide:std::max(1,guide/24);
      if(beam(s,width))f=Live;
    }
    if(f==Live){witness(s);++verified;}
    return f;
  }
};
} // namespace certificate
