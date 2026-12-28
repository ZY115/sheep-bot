// Independent fallback for the few large recognized graphs. Consume one
// tile per visit. Stop if an all-bright suffix is possible, since then the
// intersection of required dim tiles in all suffixes must be empty.
#pragma once
#include <array>
#include <bit>
#include <unordered_map>
namespace exact_suffix {
using U=unsigned __int128;
using Graph=lane::Closures<U>;
using lane::K;
using lane::Skyline;
struct Answer {bool success=false;U forced=0;};
struct Direct {
  Graph g{};
  U dim=0,impossible=0,lit=0;
  struct Hash {
    size_t operator()(U u)const{
      return size_t(u)^std::rotl(size_t(u>>64),27);
    }
  };
  std::unordered_map<U,Answer,Hash> memo;
  int work=0;
  bool cut=false;
  static U bit(int i){return Graph::bit(i);}
  static int one(U x){return Graph::firstBit(x);}
  bool init(const View& v,const Skyline& sky,U unseen){
    if(!g.prepare(v,sky,3,0))return false;
    for(int i=0;i<g.size;++i){
      if(!v.lit[i])dim|=bit(i);else lit|=bit(i);
      if(g.closure[i]&unseen)impossible|=bit(i);
    }
    return true;
  }
  bool bright(U options,U chosen,int occupied,int depth)const{
    int groups[3]{};
    for(int i=0;i<g.types;++i){
      int t=g.active[i];
      int c=(g.bar[t]+Graph::count(chosen&g.color[t]))%3;
      int n=(c+Graph::count(options&g.color[t]))/3;
      if(n){
        ++groups[c];
        groups[0]+=n-1;
      }
    }
    if(groups[0]+groups[1]+groups[2]<depth)return false;
    // A first clearance leaves <=4 staged; all other groups fit.
    return groups[2]||(groups[1]&&occupied<=5)||occupied<=4;
  }
  Answer suffix(U chosen,U allowed,int occupied,int depth){
    if(!depth)return {true,0};
    // At a fixed initial horizon the chosen set fixes both the tray
    // counts and the number of groups cleared, regardless of order.
    if(auto it=memo.find(chosen);it!=memo.end())return it->second;
    auto save=[&](Answer z){if(!cut)memo.emplace(chosen,z);return z;};
    if(++work>500000){cut=true;return {};}
    U options=0;
    for(U m=allowed&~chosen;m;m&=m-1){
      int i=one(m);
      if(!(g.closure[i]&~(chosen|bit(i))))options|=bit(i);
    }
    if(bright(options&lit,chosen,occupied,depth))return save({true,0});
    Answer result{};
    for(U m=options;m&&!cut;m&=m-1){
      int i=one(m);
      U same=g.color[g.suit[i]];
      int hit=(g.bar[g.suit[i]]+Graph::count(same&chosen))%3==2;
      int next=occupied+1-3*hit;
      if(next>6)continue;
      Answer child=suffix(chosen|bit(i),allowed,next,depth-hit);
      if(!child.success)continue;
      U use=child.forced|(bit(i)&dim);
      result.forced=result.success?(result.forced&use):use;
      result.success=true;
      if(!result.forced)break;
    }
    return save(result);
  }
  Answer at(int i,int depth,bool truth){
    if(!(bit(i)&lit))return {};
    const int hit=g.bar[g.suit[i]]==2;
    int n=g.occupied+1-3*hit;
    if(n>6)return {};
    memo.clear();
    return suffix(bit(i),g.enabled&~(truth?impossible:0),n,depth-hit);
  }
};
} // namespace exact_suffix
