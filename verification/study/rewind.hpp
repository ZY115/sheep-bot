// Offline suffix search. Only for certifying failures in trace diagnostics.
// A cut in the DAG fixes the tray, regardless of the order on either side.
#pragma once
#include "vault.hpp"
namespace rewind_search {
using namespace vault;

struct Back {
  Judge& j;
  Set below[N]{},up[N]{};
  int weight[N]{},rank[N]{},ncolors=0;
  const vector<State>& fixed;
  struct Step {int from,tile;};
  struct Cell {
    State left{};       // suffix already chosen, and tray just before it
    Set ready{};        // reverse-exposed cards not yet in the suffix
    uint64_t hash=0;
    Step path{-1,-1};
    int cap=0,power=0,free=0,cost=0,volume=0,potential=0,mix=0;
  };
  struct Output {
    int best=-1,maxdepth=0,bridges=0;
    int64_t touched=0,expanded=0,met=0,dups=0;
    vector<int> route;
  } result;
  int strategy;
  uint64_t token[N]{};

  Back(Judge& judge,const vector<int>& played,const vector<State>& positions,int policy):
       j(judge),fixed(positions),strategy(policy){
    mt19937_64 gen(1167927101u+policy);
    for(int i=0;i<j.n;++i){
      ncolors=max(ncolors,j.kind[i]+1);
      j.above[i].each([&](int p){below[p].add(i);});
      Set other{};
      j.above[i].each([&](int p){other=other|minusSet(j.deps[p],Vault::bitOf(p));});
      up[i]=minusSet(j.above[i],other);
      rank[i]=j.n;token[i]=gen();
      weight[i]=min(j.deps[i].count(),64);
    }
    for(int k=0;k<int(played.size());++k)rank[played[k]]=k;
  }
  static bool canUndo(const State& s,int t){return s.counts[t]>0||s.tray<=4;}
  static void undo(State& s,int i,int t){
    s.rem.add(i);++s.n;
    if(s.counts[t]){--s.counts[t];--s.tray;}
    else {s.counts[t]=2;s.tray+=2;}
  }
  void score(Cell& a)const{
    int n[K]{},publicLeft=0,flex=0,active=0,reach=0;
    a.ready.each([&](int i){
      ++n[j.kind[i]];
      publicLeft+=rank[i]<a.cap;
      if(rank[i]>=a.cap&&canUndo(a.left,j.kind[i])){
        active+=!empty(up[i]);
        reach+=weight[i];
      }
    });
    int shortfall=a.left.tray,exits=0;
    for(int t=0;t<ncolors;++t){
      int q=a.left.counts[t];
      int spare=min(q,n[t]);
      shortfall-=spare;
      exits+=spare>0;
      flex+=n[t]-spare>=3;
    }
    a.cost=a.left.tray;
    a.free=-shortfall;
    a.volume=a.ready.count()-publicLeft;
    a.potential=reach/5+active*4+exits*5+flex*8;
    a.mix=(a.hash>>17)&63;
  }
  static int value(const Cell& a,int mode){
    switch(mode){
      case 0:return 100000*a.cap+a.power-80*a.cost+16*a.free+2*a.volume;
      case 1:return 100000*a.cap+2*a.power-9*a.cost+72*a.free+a.potential;
      case 2:return 8*a.cap+2*a.power-18*a.cost+40*a.free+4*a.volume+2*a.potential;
      case 3:return 10*a.cap+a.power-14*a.cost+34*a.free+3*a.volume+2*a.potential+a.mix;
      case 4:return 100000*a.cap-37*a.cost+80*a.free+8*a.volume+2*a.potential+a.mix;
      case 5:return 100000*a.cap+3*a.power-28*a.cost+48*a.free+4*a.volume+3*a.mix;
      default:return 100000*a.cap+a.power-10*a.cost+40*a.free+3*a.volume+a.potential+4*a.mix;
    }
  }

  // Most of the two searches need not agree on an exact midpoint. Try a
  // small connecting path using the unassigned cards, in forward order.
  bool stitch(const State& s,const Set& target,int& budget,vector<int>& gap){
    if(s.rem==target)return true;
    if(--budget<0)return false;
    ++result.met;
    const auto need=minusSet(s.rem,target);
    Set open{},clear{},pair{};
    need.each([&](int i){
      if(!empty(j.above[i]&need))return;
      int c=s.counts[j.kind[i]];
      if(c==2)clear.add(i);
      else if(s.tray<6)(c?pair:open).add(i);
    });
    for(auto moves:{clear,pair,open}){
      while(!empty(moves)){
        int i=first(moves);moves.drop(i);
        State x=s;x.take(i,j.kind[i]);
        gap.push_back(i);
        if(stitch(x,target,budget,gap))return true;
        gap.pop_back();
        if(budget<=0)return false;
      }
    }
    return false;
  }
  using Trace=vector<vector<Step>>;
  void test(const Cell& a,const Trace& history,int depth,int allowance){
    int cap=a.cap;
    if(cap<=result.best||fixed[cap].n-a.left.n>40)return;
    require(subset(a.left.rem,fixed[cap].rem));
    ++result.bridges;
    vector<int> solution;
    if(!stitch(fixed[cap],a.left.rem,allowance,solution))return;
    Step step=a.path;
    for(int k=depth-1;k>=0;--k){
      solution.push_back(step.tile);
      if(k)step=history[k-1][step.from];
    }
    j.remember(fixed[cap],solution);
    result.best=cap;result.route=std::move(solution);
  }

  Output search(int lo,int hi,int width,int allowance){
    require(lo>=-1&&hi>lo+1&&hi<=int(fixed.size())&&width>0);
    Trace history;
    Cell end;
    end.cap=hi-1;
    for(int i=0;i<j.n;++i)if(empty(below[i]))end.ready.add(i);
    result=Output{};
    result.best=lo;
    const unsigned size=bit_ceil(unsigned(width)*32u);
    vector<int> table(size,-1);
    vector<Cell> layer{end},next;
    // A direct-mapped hit is a duplicate only when every bit agrees. A
    // collision can waste width but cannot create an accepted suffix.
    for(int d=1;d<=j.n&&d+result.best<=j.n&&!layer.empty();++d){
      next.clear();
      std::fill(table.begin(),table.end(),-1);
      for(int k=0;k<int(layer.size());++k){
        auto& a=layer[k];
        ++result.expanded;
        a.ready.each([&](int i){
          int t=j.kind[i];
          if(rank[i]<=result.best||!canUndo(a.left,t))return;
          ++result.touched;
          Cell b=a;
          b.cap=min(a.cap,rank[i]);
          b.hash^=token[i];
          b.path={k,i};
          undo(b.left,i,t);
          auto& h=table[unsigned(b.hash)&(size-1)];
          if(h>=0&&next[h].left.rem==b.left.rem){++result.dups;return;}
          b.power+=weight[i];b.ready.drop(i);
          up[i].each([&](int r){if(subset(below[r],b.left.rem))b.ready.add(r);});
          score(b);
          h=int(next.size());
          next.push_back(b);
        });
      }
      if(next.empty())break;
      result.maxdepth=d;
      if(int(next.size())>width){
        auto retain=[&](int l,int r,int mode){
          if(l==r)return;
          nth_element(next.begin()+l,next.begin()+r,next.end(),[&](auto& x,auto& y){
            int u=value(x,mode),v=value(y,mode);
            return u!=v?u>v:x.hash>y.hash;
          });
        };
        int half=width/2;
        if(strategy==0){
          retain(0,width/4,0);retain(width/4,half,1);
          retain(half,3*width/4,2);retain(3*width/4,width,3);
        }else if(strategy==1){
          retain(0,width/4,4);retain(width/4,half,5);
          retain(half,3*width/4,6);retain(3*width/4,width,1);
        }else{
          retain(0,half,3);retain(half,width,6);
        }
        next.resize(width);
      }
      // If several prefixes meet the same depth, try the closest one
      // first. Never mark a state impossible after pruning or a timeout.
      int high=0,attempts=0;
      for(auto& a:next)high=max(high,a.cap);
      for(auto& a:next){
        if(a.cap<=result.best)continue;
        int m=j.n-d-a.cap;
        if(m>40||(m>4&&(a.cap<high||attempts>=24)))continue;
        ++attempts;
        test(a,history,d,allowance);
        if(result.best==hi-1)return result;
      }
      auto& entries=history.emplace_back();
      entries.reserve(next.size());
      for(auto& b:next)entries.push_back(b.path);
      layer.swap(next);
    }
    return result;
  }
};
} // namespace rewind_search
