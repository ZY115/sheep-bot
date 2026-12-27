// Offline relaxation for a game dealt *in order of first observations*.
// A single fixed sequence supplies all faces as they become visible. This
// does not assert that another policy on a static board sees that sequence.
#pragma once
#include "certificate.hpp"
#include <numeric>
#include <source_location>
#include <string>
#include <unordered_set>
#include <cmath>
namespace quota {
using certificate::Tile;
inline void require(bool ok,std::source_location src=std::source_location::current()){
  if(!ok)throw std::logic_error(std::string(src.file_name())+" line "+std::to_string(src.line()));
}
using Mask=std::uint64_t;
using std::vector;
struct Geometry {
  int n;
  vector<Tile> a;
  vector<vector<int>> top;
  vector<vector<Mask>> cover;
  explicit Geometry(vector<Tile> cards):n(int(cards.size())),a(std::move(cards)),top(n),cover(n){
    require(n>0&&n<=certificate::N&&n%3==0);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j){
      if(a[i].z>=a[j].z)continue;
      int x=a[j].x-a[i].x,y=a[j].y-a[i].y;
      if(abs(x)>=8||abs(y)>=8)continue;
      Mask m=0;
      for(int u=std::max(x,0);u<std::min(8,8+x);++u)
        for(int v=std::max(y,0);v<std::min(8,8+y);++v)m|=Mask(1)<<(u+8*v);
      top[i].push_back(j);cover[i].push_back(m);
    }
  }
  int left(int i,const vector<int>& when,int k)const{
    Mask m=0;
    for(int j=0;j<int(top[i].size());++j)
      if(when[top[i][j]]>k)m|=cover[i][j];
    return 64-std::popcount(m);
  }
};

// Delete all interactions across panels. Every legal set of cards removed
// in the real geometry restricts to an ideal in each panel. Deleting a
// blocker can only increase the number of exposed faces.
struct Panel {
  int n=0;
  vector<int> index;
  vector<vector<int>> best;
  int states=0;
  bool prepare(const Geometry& g,vector<int> ids,const vector<int>& when,int limit){
    n=int(ids.size());if(n>63)return false;
    std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){
      if(when[i]!=when[j])return when[i]<when[j];
      return g.a[i].z>g.a[j].z;
    });
    index=ids;
    vector<int> local(g.n,-1);
    for(int k=0;k<n;++k)local[index[k]]=k;
    vector<Mask> parents(n);
    vector<vector<Mask>> occlusion(n,vector<Mask>(n));
    for(int k=0;k<n;++k){
      int i=index[k];
      for(int j=0;j<int(g.top[i].size());++j){
        int v=local[g.top[i][j]];if(v<0)continue;
        require(v<k);
        parents[k]|=Mask(1)<<v;occlusion[k][v]=g.cover[i][j];
      }
    }
    best.assign(n+1,vector<int>(n+1,-1));
    // Include cells in topological order. Each ideal is visited only once.
    const Mask all=(Mask(1)<<n)-1;
    auto walk=[&](auto&& self,Mask gone,int start)->bool{
      if(++states>limit)return false;
      int shown=n;
      Mask add=0;
      for(Mask remain=all^gone;remain;remain&=remain-1){
        int i=std::countr_zero(remain);
        Mask up=parents[i]&~gone;
        if(!up){
          if(i>=start)add|=Mask(1)<<i;
          continue;
        }
        Mask occluded=0;
        for(;up;up&=up-1){
          occluded|=occlusion[i][std::countr_zero(up)];
          if(std::popcount(occluded)>38){--shown;break;}
        }
      }
      // Gone contains the first r picked cards of this panel. It is a
      // feasible extension of any forced local prefix of length <= r.
      auto& value=best[std::countr_one(gone)][std::popcount(gone)];
      value=std::max(value,shown);
      for(;add;add&=add-1){
        int i=std::countr_zero(add);
        if(!self(self,gone|(Mask(1)<<i),i+1))return false;
      }
      return true;
    };
    if(!walk(walk,0,0))return false;
    for(int r=n-1;r>=0;--r)
      for(int m=r;m<=n;++m)best[r][m]=std::max(best[r][m],best[r+1][m]);
    for(int r=0;r<=n;++r)for(int m=r;m<=n;++m)
      require(best[r][m]>=m&&best[r][m]<=n&&(m==r||best[r][m]>=best[r][m-1]));
    return true;
  }
};

struct Envelope {
  vector<Panel> panels;
  const Geometry& g;
  vector<int> when,faceOrder,first;
  long long states=0;
  int limit;
  Envelope(const Geometry& board,const vector<int>& actual,int bound=2048):
    g(board),when(g.n,g.n+1),first(g.n,-1),limit(bound){
    for(int k=0;k<int(actual.size());++k){
      int i=actual[k];require(i>=0&&i<g.n&&when[i]==g.n+1);when[i]=k+1;
    }
    for(int i=0;i<g.n;++i){
      if(when[i]<=g.n)require(g.left(i,when,when[i]-1)==64);
      // Break ties between simultaneous observations by raw input order.
      int l=-1,h=int(actual.size())+1;
      while(h>l+1){
        int m=(h+l)/2;
        if(g.left(i,when,m)>=26)h=m;
        else l=m;
      }
      first[i]=h;
    }
    faceOrder.resize(g.n);std::iota(faceOrder.begin(),faceOrder.end(),0);
    std::stable_sort(faceOrder.begin(),faceOrder.end(),[&](int i,int j){return first[i]<first[j];});
    vector<int> ids(g.n);std::iota(ids.begin(),ids.end(),0);split(ids);
  }
  void split(vector<int> ids){
    Panel test;
    bool ok=test.prepare(g,ids,when,limit);states+=test.states;
    if(ok){panels.push_back(std::move(test));return;}
    int n=int(ids.size());require(n>1);
    // Cut a minimum number of overlaps. No tile labels enter this choice.
    int best=100000000,mid=0;
    vector<int> sorted;
    for(int side=0;side<3;++side){
      auto axis=[&](int i){return side==0?g.a[i].x:side==1?g.a[i].y:g.a[i].z;};
      std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){
        return axis(i)==axis(j)?i<j:axis(i)<axis(j);});
      vector<int> index(g.n,-1),cross(n+1);
      for(int c=0;c<n;++c)index[ids[c]]=c;
      for(int c=0;c<n;++c)for(int j:g.top[ids[c]])if(index[j]>=0){
        int m=index[j];++cross[std::min(m,c)+1];--cross[std::max(m,c)+1];
      }
      int total=0;
      for(int k=1;k<n;++k){
        total+=cross[k];
        if(n>=8&&std::min(k,n-k)<n/8)continue;
        int score=total*1024+std::abs(2*k-n);
        if(score<best){best=score;mid=k;sorted=ids;}
      }
    }
    require(mid>0&&mid<n);
    split(vector<int>(sorted.begin(),sorted.begin()+mid));
    split(vector<int>(sorted.begin()+mid,sorted.end()));
  }

  vector<int> upper(int k)const{
    vector<int> dp(1,0);
    for(const auto& p:panels){
      int r=0;while(r<p.n&&when[p.index[r]]<=k)++r;
      vector<int> next(dp.size()+p.n-r,-1);
      for(int j=0;j<int(dp.size());++j)for(int m=r;m<=p.n;++m)
        next[j+m-r]=std::max(next[j+m-r],dp[j]+p.best[r][m]);
      dp.swap(next);
    }
    require(int(dp.size())==g.n-k+1&&dp.back()==g.n);
    return dp;
  }
  // A g-th triple is compulsory by tap 3*g+4. Its last card must be
  // observed by tap 3*g+3. By then, at most upper[d] faces can be known.
  // Every unavailable face currently in view must also be discounted.
  struct Miss {int g=0,need=0,allowed=0,available=0;};
  Miss deficit(int k,bool locked)const{
    auto hi=upper(k);
    int seen=0;
    while(seen<g.n&&first[faceOrder[seen]]<=k)++seen;
    require(seen<=hi[0]);
    vector<int> cnt(certificate::K),ready(g.n),used(certificate::K);
    if(locked)for(int i=0;i<g.n;++i)if(when[i]<=k)++used[g.a[i].t];
    int prefix=0,groups=0;
    auto insert=[&](int i){int c=g.a[i].t;require(c>=0&&c<certificate::K);groups+=++cnt[c]%3==0;};
    for(int j=0;j<seen;++j){
      int i=faceOrder[j];
      if(!locked||when[i]<=k)continue;
      int need=0;
      for(int a:g.top[i])if(when[a]>k)++need;
      ready[i]=need;
    }
    for(int d=0;k+d<g.n;++d){
      int deadline=k+d;
      if(deadline<6||deadline%3)continue;
      int allowed=d==0?seen:hi[d];
      while(prefix<allowed){
        int i=faceOrder[prefix++];
        if(ready[i]<=d)insert(i);else ready[i]=-ready[i];
      }
      if(locked)for(int j=0;j<seen;++j){
        int i=faceOrder[j];
        if(ready[i]<0&&-ready[i]<=d){insert(i);ready[i]=0;}
      }
      int must=(deadline-3)/3;
      // An abundance of one face cannot finish its triple in the one
      // remaining move unless two of that face are already in the tray.
      int possible=groups;
      if(locked){
        possible=0;
        for(int t=0;t<certificate::K;++t)
          possible+=std::min(cnt[t],used[t]+d+1)/3;
      }
      if(possible<must)return {must,d,allowed,possible};
    }
    return {};
  }
};
} // namespace quota
