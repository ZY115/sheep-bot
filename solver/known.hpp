// 在原始画面上找出下一次消除需要的同图案牌和所有挡牌。
// 只给已知图案作证，不假定未知牌的图案。输出最多改一张，其余等画面核实。
#pragma once
#include <bit>
#include "guess.hpp"
#include "tree.hpp"
#include "frontier.hpp"

namespace sheep {
struct Known {
  using Bits=uint64_t;
  static constexpr int N=63;
  static constexpr Bits bad=Bits(1)<<N;
  static Bits bit(int i){return Bits(1)<<i;}
  Bits bright=0;
  Bits needs[N]{}, possible=0;
  int depth[N]{},opens[N]{},stranded[N]{},lead[N]{};
  bool follows=false;
  Known(const View& v,const std::vector<int>& line){
    const int n=int(v.type.size()),room=CAP-int(v.bar.size());
    if(n>N || n==0 || room<1 || room>4 || line.empty())return;
    std::array<Bits,MAXT> group{};
    int cnt[MAXT]{};
    for(int t:v.bar)++cnt[t];
    for(int i=0;i<n;++i){
      if(v.type[i]<0) {needs[i]=bad;continue;}
      group[v.type[i]] |= bit(i);
      if(v.lit[i]){bright|=bit(i);continue;}
      for(int j=0;j<n;++j){
        if(v.pos[j].z>v.pos[i].z && Board::overlap(v.pos[i],v.pos[j])) {
          needs[i]|=bit(j);
          if(v.lit[j])++opens[j];
        }
      }
      if(!needs[i])needs[i]=bad;
    }
    if(v.held>=0 && v.held<n)bright&=~bit(v.held);
    Bits prefix=0;
    for(int i:line){
      if(i<0 || i>=n){prefix=bad;break;}
      prefix|=bit(i);
    }
    auto use=[&](Bits base){
      Bits take=base, pending=base;
      while(pending){
        if((take&bad) || std::popcount(take)>room)return;
        int j=std::countr_zero(pending);
        pending&=pending-1;
        pending|=needs[j]&~take;
        take|=needs[j];
      }
      if((take&bad) || std::popcount(take)>room)return;
      if(!(prefix&~take))follows=true;
      possible|=take&bright;
      // 消掉这一组后，有几种槽内单张在剩下的可辨认牌中一张同伴也没有？
      int isolated=0;
      for(int t=0;t<MAXT;++t){
        int after=(cnt[t]+std::popcount(group[t]&take))%3;
        if(after==1 && !(group[t]&~take))++isolated;
      }
      for(Bits ready=take&bright;ready;ready&=ready-1){
        int k=std::countr_zero(ready), count=std::popcount(take);
        int blocker=!(base&bit(k));
        if(!depth[k] || depth[k]>count ||
           (depth[k]==count && (isolated<stranded[k] || (isolated==stranded[k] && blocker>lead[k])))){
          depth[k]=count;
          stranded[k]=isolated;
          lead[k]=blocker;
        }
      }
    };
    for(int t=0;t<MAXT;++t){
      const int need=3-cnt[t];
      if(need<1 || need>room || std::popcount(group[t])<need)continue;
      for(Bits x=group[t];x;x&=x-1){
        const Bits a=x&-x;
        if(need==1){use(a);continue;}
        for(Bits y=x&(x-1);y;y&=y-1){
          const Bits b=a|(y&-y);
          if(need==2){use(b);continue;}
          for(Bits z=y&(y-1);z;z&=z-1)use(b|(z&-z));
        }
      }
    }
  }
};

// 到底要用哪张来凑第三张？如果第二组已完整亮出，且还有安全空位，
// 可以先取第二组的盲堆顶牌。看完新牌，原先的三消仍然可用。
inline int keepOptions(const View& v,const Known& p,int old,bool predict){
  using Bits=Known::Bits;
  Bits by[MAXT]{},piles=0,hits=0;
  int bar[MAXT]{},n=int(v.bar.size());
  for(int t:v.bar)++bar[t];
  for(Bits b=p.bright;b;b&=b-1){
    const int i=std::countr_zero(b), t=v.type[i];
    by[t]|=Known::bit(i);
    if(v.pile[i]>0)piles|=Known::bit(i);
    if(bar[t]==2)hits|=Known::bit(i);
  }
  Bits next=0,ready=0;
  for(int t=0;t<MAXT;++t){
    if(bar[t]>=2 || bar[t]+std::popcount(by[t])<3)continue;
    next|=by[t];
    if(3-bar[t]<=CAP-n)ready|=by[t];
  }
  auto most=[&](Bits b,auto score){
    int ans=-1;
    for(;b;b&=b-1){
      const int j=std::countr_zero(b);
      if(ans<0 || score(j)>score(ans))ans=j;
    }
    return ans;
  };
  if(hits){
    if(std::popcount(hits)>=2){
      // 有后续时先看堆下。缺后续时优先打开被多张牌共用的挡牌。
      if(next && (piles&hits))return std::countr_zero(piles&hits);
      if(!next){
        int i=most(hits,[&](int j){return p.opens[j];});
        if(p.opens[i]>=2)return i;
      }
    }
    if(!(hits&piles) && n<=CAP-2 && (next&piles))return std::countr_zero(next&piles);
    return -1;
  }
  if(ready && n>=4){
    // 候选都能在槽满前消除。先清已铺开的组，保留翻堆的选择。
    return most(ready,[&](int i){
      int t=v.type[i],total=0;
      for(Bits b=by[t];b;b&=b-1)total+=p.opens[std::countr_zero(b)];
      return std::tuple{!(piles&by[t]),bar[t],total,-std::countr_zero(by[t]),
                        v.pile[i]>0,p.opens[i],i==old};
    });
  }
  if(ready || p.possible || n>CAP-2)return -1;
  // 只能靠新牌时，先限于有搭档的盲堆。同档之间用本局已经看见的牌预估。
  Bits options=0;
  for(Bits b=piles;b;b&=b-1){
    int i=std::countr_zero(b),t=v.type[i];
    if(bar[t]+std::popcount(by[t])>=2)options|=Known::bit(i);
  }
  if(std::popcount(options)<=1)return options?std::countr_zero(options):-1;
  double chance[Known::N]{};
  if(predict && v.pastType.size()==v.past.size()){
    int k=0;
    for(int t:v.type)k=std::max(k,t+1);
    for(int t:v.pastType)k=std::max(k,t+1);
    if(k>=7 && k<=17){
      Context ctx(v,std::max(15,k)+1);
      if(ctx.distinct==k)for(Bits b=options;b;b&=b-1){
        int i=std::countr_zero(b);
        auto dist=frontier::predict(v,ctx,i,k);
        for(int t=0;t<k;++t){
          const int have=bar[t]+(v.type[i]==t),missing=2-have;
          if(missing>=0 && n+2+missing<=CAP && std::popcount(by[t]&~Known::bit(i))>=missing)
            chance[i]+=dist[t];
        }
      }
    }
  }
  return most(options,[&](int i){return std::tuple{bar[v.type[i]],chance[i],v.pile[i]};});
}


// 低置信度才比较已知局部走法。不得覆盖完整通关路线。
inline bool protectKnown(const View& v,Plan& a,int mode=1,int conserve=3){
  if(!mode || v.hidden!=-1 || v.mixed || v.moves || v.shuffles || v.undos || a.c.empty() || a.line.empty()
      || v.bar.size()<3 || v.bar.size()>6 || a.c.front().routeMoves>=0
      || v.pile.size()!=v.type.size() || v.type.size()>Known::N || v.type.size()!=v.pos.size() || v.type.size()!=v.lit.size()
      || std::any_of(v.out.begin(),v.out.end(),[](int n){return n!=0;}))return false;
  const auto& best=a.c.front();
  if(best.tile<0 || size_t(best.tile)>=v.type.size() || !v.lit[best.tile] ||
     best.tile==v.held || v.type[best.tile]<0 || v.type[best.tile]>=MAXT)return false;
  const bool tight=mode==1 ? best.win<=.005 && best.value<=.085 :
                   mode==2 ? best.win<=.08 && best.value<=.24 :
                   mode==3 ? best.win<=.35 && best.value<=.58 : true;
  const bool weak=conserve && best.win<=.04 && best.value<=.12;
  if(!tight && !weak)return false;
  // ahead 会把一个能消的动作放在末尾，前面插入另一次点击。
  // 若插入的图案还有一张在盲堆上，先取堆顶再观察，保留原有的消除。
  int count[MAXT]{};
  for(int t:v.bar)++count[t];
  const bool delayed=best.tile!=a.line.front();
  if(delayed && (a.line.back()!=best.tile || count[v.type[best.tile]]!=2 ||
                 v.bar.size()>=CAP-1 || !weak))return false;
  bool clears=false;
  for(int i:a.line){
    if(i<0 || size_t(i)>=v.type.size() || v.type[i]<0)return false;
    if(++count[v.type[i]]==3){clears=true;break;}
  }
  const Known paths(v,a.line);
  auto select=[&](int choice){
    auto it=std::find_if(a.c.begin(),a.c.end(),[&](const Candidate& c){return c.tile==choice;});
    if(it==a.c.end())a.c.insert(a.c.begin(),Candidate{choice,0.f});
    else std::rotate(a.c.begin(),it,it+1);
    a.line={choice};
    return true;
  };
  if(weak && conserve>=2){
    const int chosen=keepOptions(v,paths,best.tile,conserve>=3);
    if(delayed){
      if(chosen>=0 && v.pile[chosen]>0 && v.type[chosen]==v.type[a.line.front()])return select(chosen);
      return false;
    }
    if(chosen>=0 && chosen!=best.tile)return select(chosen);
  }
  if(delayed)return false;
  if(v.bar.size()>=CAP-1)return false;
  if(weak && !clears && a.line.size()==1 && paths.stranded[best.tile]>0){
    int choice=-1,merit=-1;
    for(Known::Bits b=paths.possible;b;b&=b-1){
      int i=std::countr_zero(b);
      if(paths.stranded[i] || paths.depth[i]>paths.depth[best.tile])continue;
      int score=(5-paths.depth[i])*100+paths.lead[i]*32+paths.opens[i];
      if(score>merit){choice=i;merit=score;}
    }
    if(choice>=0)return select(choice);
  }
  if(!tight || clears || !paths.possible || paths.follows)return false;
  if(paths.depth[best.tile]) {
    if(a.line.size()<2)return false;
    a.line.resize(1);
    return true;
  }
  auto first=a.c.end();
  for(auto it=a.c.begin();it!=a.c.end();++it){
    const int i=it->tile;
    if(i<0 || size_t(i)>=v.type.size() || !paths.depth[i])continue;
    if(first==a.c.end() || paths.depth[i]<paths.depth[first->tile]
       || (paths.depth[i]==paths.depth[first->tile] && paths.opens[i]>paths.opens[first->tile]))first=it;
  }
  if(first==a.c.end())return false;
  std::rotate(a.c.begin(),first,first+1);
  a.line={a.c.front().tile};
  return true;
}
} // namespace sheep
