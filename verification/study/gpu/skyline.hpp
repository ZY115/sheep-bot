// A second observer using the geometry of already seen cards only. It does
// not build or sample hidden boards. Its cost is bounded by the visible
// contact graph and histories. Components identify piles, towers and caps.
#pragma once
#include "belief.hpp"
#include "district.h"
namespace lane {
struct Skyline {
  struct Part {
    int left=10000,top=10000,right=-10000,bottom=-10000;
    int size=0,gone=0,open=0,stack=0,level=0,slope=0,repeat=0,minimum=MAXN+1;
    void put(const Pos& p,int h,bool old,bool bright,int pile){
      left=std::min(left,p.x);right=std::max(right,p.x);
      top=std::min(top,p.y);bottom=std::max(bottom,p.y);
      ++size;gone+=old;open+=bright;stack=std::max(stack,pile);
      level=std::max(level,h);minimum=std::min(minimum,h);
    }
  };
  int n,m;
  std::vector<Pos> place;
  std::vector<int> parent,depth,height,order;
  std::vector<Part> part;
  std::vector<std::vector<int>> above;
  std::vector<Action> option;
  std::vector<std::array<float,24>> auxiliary;
  Stats q{};
  Topology topo{};
  int root(int i){
    while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}
    return i;
  }
  bool read(const View& v,int kinds){
    n=int(v.pos.size());m=n+int(v.past.size());
    if(!n||m>MAXN||v.bar.size()>=CAP||v.held>=0||v.mixed||kinds<1||kinds>K||
       v.past.size()!=v.pastType.size()||v.pos.size()!=v.type.size()||
       v.pos.size()!=v.lit.size()||v.pos.size()!=v.pile.size())return false;
    place=v.pos;place.insert(place.end(),v.past.begin(),v.past.end());
    auto suit=[&](int i){return i<n?v.type[i]:v.pastType[i-n];};
    parent.resize(m);depth.assign(m,1);order.resize(m);height.resize(m);
    part.resize(m);option.resize(n);above.resize(m);auxiliary.resize(n);
    for(int i=0;i<m;++i){
      parent[i]=order[i]=i;
      if(suit(i)<0||suit(i)>=kinds||place[i].x>=FAR)return false;
    }
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return place[a].z>place[b].z;});
    // Use only the ordering of overlapping cards. Input z may have gaps.
    for(int j=0;j<m;++j){
      const int i=order[j];
      for(int k=0;k<j;++k){
        int a=order[k];
        if(!Board::overlap(place[a],place[i]))continue;
        if(place[a].z==place[i].z)continue;
        parent[root(i)]=root(a);
        depth[i]=std::max(depth[i],depth[a]+1);
        above[i].push_back(a);
      }
    }
    int peak=0,components=0,seenPiles=0,known=0;
    for(int i=0;i<m;++i){
      auto& c=part[root(i)];
      if(!c.size)++components;
      c.put(place[i],depth[i],i>=n,i<n&&v.lit[i],i<n?v.pile[i]:0);
      for(int a:above[i]){
        int dx=std::abs(place[a].x-place[i].x),dy=std::abs(place[a].y-place[i].y);
        c.slope+=dx+dy==1;
        c.repeat+=dx+dy==0;
      }
      peak=std::max(peak,depth[i]);
      if(i<n&&v.pile[i]>0){++seenPiles;known+=v.pile[i];}
    }
    q.types=kinds;q.slot=int(v.bar.size());
    q.left=std::max(n+known,240-(m-n));
    for(int t:v.bar)if(t<0||t>=kinds||++q.held[t]>2)return false;
    for(int i=0;i<m;++i){
      const auto& c=part[root(i)];
      const int local=depth[i]-c.minimum+1;
      const bool column=c.stack>0||c.slope>0;
      const int roof=column?c.level+c.stack:
               c.level>=6||c.size>=15?std::max(c.level,23):
               c.size>=10?std::max(c.level,5):std::max(c.level,3);
      const int h=height[i]=i<n&&v.pile[i]>0?v.pile[i]+1:std::max(1,roof-local+1);
      const int t=suit(i);
      topo.put(t,h);
      if(i>=n){++q.took[t];continue;}
      if(!v.lit[i]){++q.dim[t];++q.known;continue;}
      ++q.free[t];++q.open;
      q.h=std::max(q.h,h);q.tall[t]=std::max(q.tall[t],h);
      auto& a=option[i];a.type=t;a.h=h;
      if(v.pile[i]>0){
        a.n=1;a.blockers[0]=1;a.visible[0]=0;a.label[0]=-1;a.childH[0]=v.pile[i];
      }
      auto& z=auxiliary[i];
      z[0]=c.size/120.f;z[1]=c.gone/120.f;z[2]=c.open/20.f;
      z[3]=c.level/24.f;z[4]=c.slope*.1f;z[5]=c.repeat*.005f;
      z[6]=(c.right-c.left)/56.f;z[7]=(c.bottom-c.top)/64.f;
      z[8]=column;z[9]=c.size>=15;z[10]=c.level>=5;
      z[11]=local*.05f;z[12]=(c.level-local)*.05f;
      z[13]=int(above[i].size())*.05f;z[14]=components*.1f;
      z[15]=peak*.05f;z[16]=seenPiles*.5f;z[17]=known*.05f;
      z[18]=(c.size-c.gone)*.025f;
      for(int u:above[i]){
        int dx=std::abs(place[u].x-place[i].x),dy=std::abs(place[u].y-place[i].y);
        z[19]+=(dx==0&&dy==0)*.1f;
        z[20]+=(dx==4&&dy==4)*.1f;
        z[21]+=(dx+dy==4)*.1f;
        z[22]+=(suit(u)==t)*.25f;
      }
      z[23]=(c.level==local);
    }
    for(int u=0;u<n;++u)if(!v.lit[u]){
      int active=0,dim=0;
      for(int i:above[u])if(i<n){++active;dim+=!v.lit[i];}
      if(!active||dim)continue;
      q.near[v.type[u]]+=active==1;
      for(int i:above[u])if(i<n){
        auto& a=option[i];
        if(a.n>=6)continue;
        int j=a.n++;
        a.blockers[j]=active;a.visible[j]=1;a.label[j]=v.type[u];a.childH[j]=height[u];
      }
    }
    for(int t=0;t<kinds;++t){
      int c=q.held[t],f=q.free[t],s=c+f;
      q.hit+=c==2&&f>0;q.pairs+=c==2;
      if(s>=3){++q.group;q.can+=c;}else q.loose+=c;
      if(s+q.dim[t]>=3)++q.could;else q.locked+=c;
    }
    for(int i=0;i<n;++i)if(v.lit[i]){
      auto& a=option[i];
      int h=height[i],freed=0,hidden=0;
      for(int j=0;j<a.n;++j)if(a.blockers[j]==1){++freed;hidden+=!a.visible[j];}
      a.load=5*(h<2?0:h<=3?1:h<=6?2:h<=10?3:h<=16?4:6)+std::min(a.n,4);
      topo.offer(q,a.type,a.h,a.load,a.n,freed,hidden);
    }
    return q.open&&(q.slot<6||q.hit);
  }
  void neighborhood(const View& v,int i,float* output)const{
    District d{};
    for(int j=0;j<m;++j)if(j!=i){
      int t=j<n?v.type[j]:v.pastType[j-n];
      d.put(q,v.type[i],t,place[i].x-place[j].x,place[i].y-place[j].y,
            height[j]-height[i],depth[j]-depth[i]);
    }
    d.describe(q,v.type[i],output);
  }
  bool extract(const View& v,const std::vector<int>& legal,std::vector<Moments>& rows)const{
    if(legal.empty())return false;
    rows.assign(legal.size(),Moments{});
    for(size_t k=0;k<legal.size();++k){
      int i=legal[k];
      if(i<0||i>=n||!v.lit[i])return false;
      const auto& a=option[i];float x[Whole];
      describe(q,a,x);topo.encode(q,a,x);
      rows[k].append(x);rows[k].close(v,i);
      std::copy(auxiliary[i].begin(),auxiliary[i].end(),rows[k].sum+Whole);
    }
    return true;
  }
};
} // namespace lane
