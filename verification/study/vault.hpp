// Offline full-information verifier. No data from this module enters a
// deployed View. Quotient interchangeable terminal reserves before searching.
#pragma once
#include "certificate.hpp"
#include <unordered_set>
namespace vault {
using namespace certificate;
inline Set minusSet(Set a,const Set& b){
  for(int i=0;i<W;++i)a.w[i]&=~b.w[i];return a;
}
inline int first(const Set& a){
  for(int i=0;i<W;++i)if(a.w[i])return 64*i+countr_zero(a.w[i]);
  return -1;
}
inline Set firstN(Set s,int n){
  Set out{};
  while(n--){
    int x=first(s);
    require(x>=0);
    out.add(x);s.drop(x);
  }
  return out;
}
inline bool empty(const Set& a){
  uint64_t any=0;for(auto v:a.w)any|=v;return !any;
}
inline bool subset(const Set& a,const Set& b){return empty(minusSet(a,b));}

struct Vault {
  Judge& j;
  Set leaves{},bank[K]{},active[K]{},under[N]{};
  int kinds=0;
  // suffixes are replayed using actual card IDs. Negative memo keys and
  // frontier deduplication alone may alias permutation-equivalent states.
  unordered_set<Set,Hash> dead;
  int64_t nodes=0,attempts=0,skipped=0,duplicates=0,terminal=0,promoted=0;
  int cap=1000000;
  vector<Judge::Turn> moves[N/3+1];

  explicit Vault(Judge& judge):j(judge){
    for(int i=0;i<j.n;++i){
      int t=j.kind[i];kinds=max(kinds,t+1);
      if(j.load[i]==1){leaves.add(i);bank[t].add(i);}else active[t].add(i);
      Set indirect{};
      j.above[i].each([&](int p){indirect=indirect|(minusSet(j.deps[p],bitOf(p)));});
      minusSet(j.above[i],indirect).each([&](int p){under[p].add(i);});
    }
  }
  static Set bitOf(int i){Set x;x.add(i);return x;}

  Set light(const State& s)const{
    Set open;
    s.rem.each([&](int i){if(empty(j.above[i]&s.rem))open.add(i);});
    return open;
  }
  Set advance(const State& y,const Set& open,const Set& used)const{
    Set now=open&y.rem;
    used.each([&](int i){under[i].each([&](int k){
      if(j.lit(y,k))now.add(k);
    });});
    return now;
  }
  Set key(const State& s)const{
    // Fixing remaining non-leaves also fixes every still blocked leaf.
    // The remaining number per suit then determines the bright leaf count.
    Set k=minusSet(s.rem,leaves);
    for(int t=0;t<kinds;++t){
      int r=(s.rem&bank[t]).count();
      if(r)k=k|firstN(bank[t],r);
    }
    return k;
  }

  void expand(const State& s,const Set& open,vector<Judge::Turn>& out){
    out.clear();
    const int slots=7-s.tray;
    for(int t=0;t<kinds;++t){
      const int need=3-s.counts[t];
      if(need>slots)continue;
      Set colors=s.rem&j.color[t];
      if(empty(colors))continue;
      // If every remaining card of this suit can be taken without touching
      // another suit, doing so immediately erases its contribution to the
      // tray in every later prefix.
      bool pure=true;
      colors.each([&](int i){
        if(pure&&!subset(s.rem&j.deps[i],colors))pure=false;
      });
      if(pure){
        out.assign(1,{firstN(colors,need),0});
        ++terminal;
        return;
      }
      const Set ready=open&colors;
      const Set live=ready&active[t],cash=ready&bank[t];
      const int free=live.count(),money=cash.count();
      // The target cannot include a non-predecessor reserve if a bright
      // non-terminal of that suit can be substituted. Among exposed
      // reserves take a fixed prefix. Blocked leaves can contribute only
      // if the available options still leave a deficit.
      int limit=max(0,need-free);
      int retain=min(money,limit);
      Set choices=active[t]&s.rem;
      if(limit>money)choices=choices|minusSet(bank[t]&s.rem,cash);
      if(retain)choices=choices|firstN(cash,retain);
      Set possible;
      choices.each([&](int i){if((s.rem&j.deps[i]).count()<=slots)possible.add(i);});
      if(possible.count()<need)continue;
      Set permitted[4];
      for(int k=1;k<=retain;++k)permitted[k]=firstN(cash,k);
      auto offer=[&](const Set& group){
        ++attempts;
        const int m=group.count();
        if(m>slots||(group&colors).count()!=need)return;
        auto chosen=group&bank[t];
        if(!empty(chosen)){
          auto used=group&cash;
          // A later exposed reserve in place of a ready reserve can also
          // be exchanged because both release nothing.
          if(!subset(ready&active[t],group)||used!=permitted[used.count()]||
             (!subset(chosen,cash)&&!subset(cash,group))){++skipped;return;}
          if(!s.counts[t]&&subset(group,cash)){++skipped;return;}
        }
        int merit=0;bool early=false;
        auto cnt=s.counts;
        group.each([&](int i){
          merit+=min(32,j.load[i]);
          if(++cnt[j.kind[i]]==3&&j.kind[i]!=t)early=true;
        });
        if(!early)out.push_back({group,merit-120*m});
      };
      Set roots=possible;
      while(!empty(roots)){
        int a=first(roots);roots.drop(a);
        auto x=j.deps[a]&s.rem;
        if(need==1){offer(x);continue;}
        Set rest=roots;
        while(!empty(rest)){
          int b=first(rest);rest.drop(b);
          auto y=x|(j.deps[b]&s.rem);
          if(need==2){offer(y);continue;}
          if(y.count()>slots)continue;
          rest.each([&](int c){offer(y|(j.deps[c]&s.rem));});
        }
      }
    }
  }

  Status dfs(const State& s,const Set& lit,int depth,int& budget,vector<int>& path){
    if(!s.n)return Live;
    const auto k=key(s);
    if(dead.contains(k))return Dead;
    if(budget<=0)return Unknown;
    ++nodes;--budget;
    auto& v=moves[depth];
    expand(s,lit,v);
    sort(v.begin(),v.end(),[](auto& a,auto& b){return a.score>b.score;});
    size_t start=path.size();
    for(auto& c:v){
      State y=s;
      c.used.each([&](int i){y.take(i,j.kind[i]);path.push_back(i);});
      auto found=dfs(y,advance(y,lit,c.used),depth+1,budget,path);
      if(found==Live)return found;
      path.resize(start);
      if(found==Unknown)return found;
    }
    if(int(dead.size())<cap)dead.insert(k);
    return Dead;
  }
  Status exact(const State& initial,int allowance){
    vector<int> path;
    Status r=dfs(initial,light(initial),0,allowance,path);
    if(r==Live)j.remember(initial,path);
    return r;
  }
  struct Cell {
    State state;
    Set open{},used{};
    int parent=0,load=0,bank=0,flex=0,breadth=0;
  };
  int64_t expanded=0;
  void grade(Cell& c)const{
    const auto& s=c.state;
    int free[K]{},working[K]{},progress=0;
    c.open.each([&](int i){
      ++free[j.kind[i]];
      if(!leaves.has(i)){++working[j.kind[i]];progress+=min(12,j.load[i]);}
    });
    int cash=0,groups=0,loose=0,near=0,reach=0,depth=0;
    for(int t=0;t<kinds;++t){
      int a=s.counts[t],f=free[t];
      if(!f&&!a)continue;
      int n=a+f;
      if(n>=3){
        cash+=a;groups+=n/3;
        reach+=min(working[t],3-a);
      }else{
        loose+=a;near+=n==2;depth+=working[t]>0;
      }
    }
    c.flex=18*cash+21*groups-21*loose+9*reach+5*near;
    c.breadth=progress+6*c.open.count()+3*near+5*depth;
  }
  static int weight(const Cell& c,int mode){
    const int price=c.state.tray;
    switch(mode){
      case 0:return c.load-160*price;
      case 1:return c.load-44*price;
      case 2:return c.load-32*price+2*c.flex+c.breadth;
      case 3:return c.load-22*price+c.flex+5*c.breadth-58*c.bank;
      case 4:return c.load*2-47*price+c.flex+2*c.breadth-38*c.bank;
      case 5:return c.load-28*price+4*c.flex+2*c.breadth-18*c.bank;
      case 6:return c.load-90*price+c.flex+c.breadth-92*c.bank;
      default:return c.load-10*price+2*c.flex+3*c.breadth;
    }
  }
  bool beam(const State& initial,int width,int mode){
    if(!initial.n)return true;
    vector<vector<Cell>> tree;
    tree.reserve(N/3+2);
    tree.push_back({Cell{initial,light(initial)}});
    for(int d=1;!tree.back().empty();++d){
      auto& prev=tree.back();
      auto& layer=tree.emplace_back();
      unordered_set<Set,Hash> seen;
      seen.reserve(10*width);
      for(int ix=0;ix<int(prev.size());++ix){
        auto& a=prev[ix];
        auto& list=moves[0];
        ++expanded;
        expand(a.state,a.open,list);
        for(auto& turn:list){
          Cell c=a;c.used=turn.used;c.parent=ix;
          auto& s=c.state;
          turn.used.each([&](int i){s.take(i,j.kind[i]);c.load+=min(j.load[i],60);c.bank+=leaves.has(i);});
          if(!s.n||j.memo.contains(s.rem)){
            vector<Set> groups{c.used};
            for(int h=d-1,p=ix;h>0;--h){
              groups.push_back(tree[h][p].used);p=tree[h][p].parent;
            }
            vector<int> path;
            for(auto it=groups.rbegin();it!=groups.rend();++it)it->each([&](int i){path.push_back(i);});
            if(s.n){
              auto tail=j.witness(s);path.insert(path.end(),tail.begin(),tail.end());
            }
            j.remember(initial,path);return true;
          }
          Set k=key(s);
          if(dead.contains(k)||!seen.insert(k).second){++duplicates;continue;}
          c.open=advance(s,a.open,c.used);
          if(mode)grade(c);
          layer.push_back(c);
        }
      }
      if(int(layer.size())<=width)continue;
      // Multiple valuations at each fixed number of completed groups.
      // The last quota admits trajectories that keep a wider active front.
      auto retain=[&](int l,int r,int code){
        if(l==r)return;
        nth_element(layer.begin()+l,layer.begin()+r,layer.end(),
            [&](auto& a,auto& b){return weight(a,code)>weight(b,code);});
      };
      if(mode==0){retain(0,width/2,0);retain(width/2,width,1);}
      else if(mode==1){
        retain(0,width/4,0);retain(width/4,width/2,2);
        retain(width/2,width*3/4,4);retain(width*3/4,width,3);
      }else if(mode==2){
        retain(0,width/4,6);retain(width/4,width/2,4);
        retain(width/2,width*3/4,5);retain(width*3/4,width,7);
      }else retain(0,width,mode);
      layer.resize(width);
      layer.shrink_to_fit();
    }
    return false;
  }
  Status solve(const State& s,int width,int allowance,int mode){
    if(!s.n||j.memo.contains(s.rem))return Live;
    if(dead.contains(key(s)))return Dead;
    if(width>0&&beam(s,width,mode)){++promoted;return Live;}
    return exact(s,allowance);
  }
};
} // namespace vault
