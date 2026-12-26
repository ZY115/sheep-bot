// Limited feasibility check on a sampled completion, never the judge's board.
// No items. A node is fully determined by its remaining cards. Look only at
// the next triple and ALL of its blockers. Extra actions may be postponed
// until the triple frees up space. An exhausted search is not evidence of loss.
#pragma once
#include <bit>
namespace sheep {
struct Finish {
  using Bits=uint64_t;
  static constexpr int N=63;
  enum Outcome : int { No=-1, Unknown=0, Yes=1 };
  struct Entry { Bits left; int result; };
  struct Action { Bits take; int key; };
  static constexpr unsigned cacheSize=1024;
  Entry cache[cacheSize]{};
  Bits needs[N]{},color[MAXT]{},all=0;
  int rank[N], tile[MAXN], active[MAXT], types=0, remaining=0, boardSize=0;
  static Bits bit(int i){return Bits(1)<<i;}
  // Requires every color's remaining inventory plus its bar count to be a
  // multiple of three. Mismatched geometry guesses are skipped, not rejected.
  bool init(const Sim& s) {
    const auto& d=s.d;
    if(d.nout || d.held>=0 || d.left<1 || d.left>N || d.slot>=CAP)return false;
    const auto& b=s.b;
    boardSize=b.n;
    int order[N],n=0;
    for(int i=0;i<b.n;++i){
      tile[i]=-1;
      if(d.where[i]>=0 || d.blk[i]){
        if(n>=N || d.type[i]<0 || d.type[i]>=MAXT)return false;
        order[n]=i;tile[i]=n;
        color[int(d.type[i])]|=bit(n);
        rank[n++]=b.height[i];
      }
    }
    if(n!=d.left)return false;
    all=bit(n)-1;
    for(int t=0;t<MAXT;++t){
      if((d.cnt[t]+std::popcount(color[t]))%3)return false;
      if(color[t])active[types++]=t;
    }
    std::sort(order,order+n,[&](int i,int j){return b.pos[i].z>b.pos[j].z;});
    for(int j=0;j<n;++j){
      int i=order[j],k=tile[i];
      needs[k]=bit(k);
      for(int a:b.above[i])if(tile[a]>=0)needs[k]|=needs[tile[a]];
    }
    return true;
  }
  int solve(Bits left) {
    if(!left)return Yes;
    Entry& e=cache[((left^(left>>28))*0x9e3779b97f4a7c15ull)>>54];
    if(e.left==left)return e.result;
    if(remaining<=0)return Unknown;
    --remaining;
    int slots=0;
    for(int j=0;j<types;++j)
      slots+=(3-std::popcount(left&color[active[j]])%3)%3;
    if(slots>=CAP)return No;
    const int room=CAP-slots;
    Action choices[48];
    int n=0;
    bool incomplete=false;
    for(int j=0;j<types;++j){
      auto group=color[active[j]]&left;
      if(!group)continue;
      const int size=std::popcount(group),want=1+(size-1)%3;
      if(want>room)continue;
      Bits reach=0;
      for(Bits m=group;m;m&=m-1){
        int i=std::countr_zero(m);
        if(std::popcount(needs[i]&left)<=room)reach|=bit(i);
      }
      if(std::popcount(reach)<want)continue;
      auto offer=[&](Bits take){
        const int amount=std::popcount(take);
        if(amount>room || std::popcount(take&group)>want)return;
        int key=90*(3-want)-390*(amount-want);
        for(Bits m=take;m;m&=m-1)key+=rank[std::countr_zero(m)]*4;
        if(n>=48){incomplete=true;return;}
        choices[n++]={take,key};
      };
      for(Bits a=reach;a;a&=a-1){
        Bits x=needs[std::countr_zero(a)]&left;
        if(want==1){offer(x);continue;}
        for(Bits b=a&(a-1);b;b&=b-1){
          Bits y=x|(needs[std::countr_zero(b)]&left);
          if(want==2){offer(y);continue;}
          if(std::popcount(y)>room)continue;
          for(Bits c=b&(b-1);c;c&=c-1)offer(y|(needs[std::countr_zero(c)]&left));
        }
      }
    }
    for(int i=0;i<n;++i){
      if(!remaining)return Unknown;
      int best=i;
      for(int j=i+1;j<n;++j)if(choices[j].key>choices[best].key)best=j;
      std::swap(choices[i],choices[best]);
      int result=solve(left&~choices[i].take);
      if(result==Yes){e={left,Yes};return Yes;}
      incomplete|=result==Unknown;
    }
    if(incomplete)return Unknown;
    e={left,No};return No;
  }
  int tryClick(int i,int limit){
    if(i<0 || i>=boardSize || tile[i]<0 || needs[tile[i]]!=bit(tile[i]))return Unknown;
    remaining=limit;
    return solve(all^bit(tile[i]));
  }
};

// Compare first actions on the same plausible assignments. Use *paired*
// wins and losses only. A sample where both routes fail says nothing about
// their relative merit. Never export a sequence based on unobserved labels.
inline int compareFinishes(const std::vector<Candidate>& c,const std::vector<Dealer>& table,
                           const Policy& p,const Budget& b,int draws,int limit,int width,int threshold){
  if(!draws || c.size()<2 || table.empty() || c.front().routeMoves>=0 ||
     !b.blindMode || b.afterItem || !c.front().runs || c.front().win>=.985)return -1;
  const int m=std::min({int(c.size()),width,8});
  int wins[8]{},losses[8]{};
  Rng r(b.seed+43148975);
  int offset=r.below(int(table.size()));
  for(int k=0;k<draws;++k){
    const Dealer& d=table[(k+offset)%table.size()];
    Sim sim(d.g.b,p);d.deal(sim,r);
    Finish f;
    if(!f.init(sim))continue;
    const int a=f.tryClick(c[0].tile,limit);
    if(a==Finish::Unknown)continue;
    for(int i=1;i<m;i++){
      int result=f.tryClick(c[i].tile,limit);
      if(result==Finish::Unknown)continue;
      wins[i]+=a<result;losses[i]+=a>result;
    }
  }
  int best=-1;double margin=0;
  for(int i=1;i<m;++i){
    const double penalty=threshold*.01*std::sqrt(double(wins[i]+losses[i]));
    const double score=wins[i]-losses[i]-penalty;
    if(score>margin && wins[i]>=2)best=i,margin=score;
  }
  return best;
}
} // namespace sheep
