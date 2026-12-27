// Offline labels only. Maximum further clears on a fully specified deal
// under a tighter cap. An interrupted subtree can be positive or unknown.
// Its unproved tail must never become a training example of impossibility.
#pragma once
#include "certificate.hpp"

namespace certificate {
struct Interval {
  int lo,hi;
  void valid()const{ require(0<=lo&&lo<=hi&&hi<=N/3); }
};
struct Horizon {
  Judge& q;
  const int cap;
  unordered_map<Set,Interval,Hash> results;
  int64_t expanded=0;
  int budget=0;
  explicit Horizon(Judge& judge,int limit):q(judge),cap(limit){
    require(3<=cap&&cap<=7);results.reserve(1024);
  }
  static int groups(const State& s){return (s.tray+s.n)/3;}

  // 'need' truncates effort, not the returned interval. Memoized results
  // are bounds on the untruncated maximum and may be reused at any depth.
  Interval visit(const State& s,int need,int depth){
    const int possible=groups(s);
    if(!possible)return {0,0};
    Interval was{0,possible};
    auto it=results.find(s.rem);
    if(it!=results.end())was=it->second;
    if(was.lo>=need||was.lo==was.hi||!budget)return was;
    ++expanded;--budget;
    auto& trials=q.pool[depth];
    State shadow=s;
    // Only Judge::expand's 'room' calculation sees the dummy occupancy.
    shadow.tray+=7-cap;
    q.expand(shadow,trials);
    Interval ans{was.lo,0};
    for(const auto& a:trials){
      if(ans.lo>=need||ans.lo>=was.hi||!budget){
        // First non-expanded closure itself witnesses one clear.
        ans.lo=max(ans.lo,1);ans.hi=was.hi;break;
      }
      State next=s;
      a.used.each([&](int i){next.take(i,q.kind[i]);});
      require(next.tray<cap&&groups(next)+1==possible);
      auto x=visit(next,need-1,depth+1);
      ans.lo=max(ans.lo,x.lo+1);
      ans.hi=max(ans.hi,x.hi+1);
    }
    ans.hi=min(ans.hi,was.hi);
    ans.valid();
    if(results.size()<32768)results.insert_or_assign(s.rem,ans);
    return ans;
  }
  // First click is legal under the actual seven-slot rule. Beginning with
  // its settled result, require every subsequent settled tray to be < cap.
  Interval first(const State& s,int i,int horizon,int limit,int demonstrated=0){
    State x=q.step(s,i);
    if(x.tray>=cap)return {0,0};
    const int initial=groups(s)-groups(x);
    require(horizon>0&&limit>=0&&demonstrated<=groups(s)&&(cap==7||!demonstrated));
    if(demonstrated>=horizon||demonstrated==groups(s))return {demonstrated,groups(s)};
    budget=limit;
    Interval b=visit(x,horizon-initial,0);
    b.lo=max(demonstrated,b.lo+initial);
    b.hi+=initial;b.valid();
    return b;
  }
};
} // namespace certificate
