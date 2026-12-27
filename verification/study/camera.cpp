// Compare choices on the exact same histories after a *simulated* phone
// has finished. The judge reconstructs the public View, then passes only
// public observations to the ranker. Never used by an active decision.
#include "screen.hpp"
#include "gpu/observed.hpp"
#include <map>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace sheep;
using Cell=std::pair<int,int>;
using Cells=std::map<Cell,int>;
using Order=std::vector<Cell>;
struct Answer {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left=0;
};
Cell at(const Pos& p){return {p.x,p.y};}
Order act(const View& v,int types,const lane::PolicyInput& cfg){
  Answer answer;Budget b;b.blindMode=true;b.most=12;b.threads=1;
  // This is a comparison of individual decisions. A fresh history
  // intentionally excludes stateful commitments from previous requests.
  lane::Trail empty;
  if(!cfg.flow.choose(v,types,b,answer,cfg,&empty))return {};
  Order order;
  for(int i:answer.line)order.push_back(at(v.pos[i]));
  return order;
}
bool different(const Order& a,const Order& b){
  if(a.empty()||b.empty())return a!=b;
  return a[0]!=b[0];
}
int main(int argc,char** argv){
  if(argc!=2)return 1;
  auto policy=std::make_unique<lane::PolicyInput>();
  policy->load();
  std::map<int,Level> levels;
  int id,index,types,m,n,h,f,dx,dy;
  std::cout<<"case,index,past,bright,miss_bright,extra_bright,dim,miss_dim,extra_dim,unknown_dim,"
             "fog_diff,changed_pile,order_violations,unmapped,conflict,bar_diff,invalid_history,"
             "ideal_active,camera_active,altered,plan,ablate_fog,ablate_layer,ablate_pile,ablate_dim,ablate_order,"
             "with_offset,offset_changes,shifted,x_only,aligned_area,raw_area,aligned_area_active\n";
  while(std::cin>>id>>index>>types>>m>>n>>h>>f>>dx>>dy){
    auto& l=levels[id];
    if(l.type.empty()){
      std::ifstream src(std::filesystem::path(argv[1])/(std::to_string(id)+".txt"));
      Pos p;int t;
      while(src>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
      if(l.type.empty())return 2;
      l.b.build();
    }
    View cam;
    for(int j=0;j<m;++j){int t;std::cin>>t;cam.bar.push_back(t);}
    Cells bright,dim,old,points,depth,pile;
    for(int j=0;j<n;++j){
      Pos p;int t,a,b;std::cin>>p.x>>p.y>>p.z>>t>>a>>b;
      p.x+=dx;p.y+=dy;
      cam.pos.push_back(p);cam.type.push_back(t);cam.pile.push_back(a);cam.lit.push_back(b);
      auto key=at(p);points[key]=j;depth[key]=p.z;pile[key]=a;
      (b?bright:dim)[key]=t;
    }
    for(int j=0;j<h;++j){
      Pos p;int t;std::cin>>p.x>>p.y>>p.z>>t;
      p.x+=dx;p.y+=dy;
      cam.past.push_back(p);cam.pastType.push_back(t);++old[at(p)];
    }
    for(int j=0;j<f;++j){
      int x,y;std::cin>>x>>y;cam.fog.push_back({x+dx,y+dy});
    }
    if(!std::cin)return 3;
    State s=fresh(l);
    std::vector<int> order(l.b.n);std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return l.b.pos[i].z>l.b.pos[j].z;});
    int removed=0,invalid=0;
    int tray[MAXT]={};
    for(int i:order)if(old[at(l.b.pos[i])]>0){
      int t=l.type[i];
      --old[at(l.b.pos[i])];++removed;
      if(l.b.visible(i,s.gone)<1.)++invalid;
      s.type[i]=t;s.gone[i]=true;tray[t]=(tray[t]+1)%3;
    }
    invalid+=removed!=h;
    for(int t=0;t<MAXT;++t)for(int j=0;j<tray[t];++j)s.bar.push_back(t);
    look(l,s);
    std::vector<int> ids;
    Level visible;visible.b=l.b;visible.type=s.type;
    View truth=screen(visible,s,ids);
    // Relabel the visible portion independently. Hidden suit ids never
    // cross the judge boundary, even for this diagnostic.
    int distinct=0;int key[MAXT];std::fill_n(key,MAXT,-1);
    auto relabel=[&](int& t){if(key[t]<0)key[t]=distinct++;t=key[t];};
    for(auto& t:truth.type)relabel(t);
    for(auto& t:truth.pastType)relabel(t);
    for(auto& t:truth.bar)relabel(t);
    int kinds=std::max(15,distinct);
    Cells lit,shade;
    int missed=0,extra=0,missedDim=0,extraDim=0,unknown=0,changedPile=0,wrongZ=0,conflict=0,unmapped=0;
    View fog=truth,z=truth,piles=truth,drop=truth,canonical=truth;
    drop.pos.clear();drop.type.clear();drop.lit.clear();drop.pile.clear();
    fog.fog=cam.fog;
    std::map<int,int> names,inverse;
    for(int i=0;i<int(ids.size());++i){
      auto p=truth.pos[i];Cell pos=at(p);
      int a=truth.type[i];
      bool open=truth.lit[i];
      auto& observed=open?bright:dim;
      (open?lit:shade)[pos]=a;
      if(!observed.contains(pos)||observed.at(pos)<0){
        if(open)++missed;else ++missedDim;
      }else{
        int b=observed[pos];
        if((names.contains(a)&&names.at(a)!=b)||(inverse.contains(b)&&inverse.at(b)!=a))++conflict;
        names[a]=b;inverse[b]=a;
        if(pile[pos]!=truth.pile[i])++changedPile;
        piles.pile[i]=pile[pos];z.pos[i].z=depth[pos];
      }
      if(open||(!open&&observed.contains(pos)&&observed[pos]>=0)){
        drop.pos.push_back(p);drop.type.push_back(a);drop.lit.push_back(open);drop.pile.push_back(truth.pile[i]);
      }
    }
    for(auto& [pos,t]:bright)extra+=!lit.contains(pos);
    for(auto& [pos,t]:dim){if(t<0)++unknown;else extraDim+=!shade.contains(pos);}
    // Compare the relative order of overlapping known pairs. Use the
    // camera grouping on matched cells. Keep unmatched layers ordered.
    for(int i=0;i<int(ids.size());++i)if(z.pos[i].z==truth.pos[i].z)
      z.pos[i].z=truth.lit[i]?1000:900+truth.pos[i].z;
    for(auto& p:z.past)p.z+=3000;
    for(int j=0;j<int(ids.size());++j)for(int i=0;i<j;++i){
      if(!Board::overlap(truth.pos[i],truth.pos[j]))continue;
      int a=truth.pos[i].z-truth.pos[j].z,b=z.pos[i].z-z.pos[j].z;
      wrongZ+=(a>0)!=(b>0)||(a<0)!=(b<0);
    }
    int badtray=0;
    for(int t:truth.bar){if(!names.contains(t))++unmapped;
      else if(std::count(truth.bar.begin(),truth.bar.end(),t)!=
              std::count(cam.bar.begin(),cam.bar.end(),names[t]))++badtray;}
    auto sf=[](const auto& source){
      auto tmp=source;std::sort(tmp.begin(),tmp.end());return tmp;
    };
    bool fogDiff=sf(cam.fog)!=sf(truth.fog);
    std::vector<int> byCell(ids.size());std::iota(byCell.begin(),byCell.end(),0);
    auto idx=[&](int k){auto pos=at(truth.pos[k]);return points.contains(pos)?points.at(pos):999;};
    std::stable_sort(byCell.begin(),byCell.end(),[&](int a,int b){return idx(a)<idx(b);});
    int k=0;
    for(int i:byCell){
      canonical.pos[k]=truth.pos[i];canonical.type[k]=truth.type[i];
      canonical.lit[k]=truth.lit[i];canonical.pile[k++]=truth.pile[i];
    }
    Order original=act(truth,kinds,*policy),observed=act(cam,types,*policy);
    auto raw=cam;
    for(auto& p:raw.pos){p.x-=dx;p.y-=dy;}
    for(auto& p:raw.past){p.x-=dx;p.y-=dy;}
    for(auto& p:raw.fog){p[0]-=dx;p[1]-=dy;}
    Order current=act(raw,types,*policy);
    for(auto& c:current){c.first+=dx;c.second+=dy;}
    auto sensor=[&](int x,int y,bool filter){
      auto v=raw;
      lane::Lens::translate(v,x,y);
      if(filter){
        View projected;
        std::vector<int> ids;
        if(!lane::Lens::project(v,2,true,projected,ids))return Order{};
        v=std::move(projected);
      }
      auto line=act(v,types,*policy);
      for(auto& c:line){c.first+=dx-x;c.second+=dy-y;}
      return line;
    };
    auto horizontal=sensor(dx,0,false);
    auto filtered=sensor(dx,dy,true);
    auto limited=sensor(0,0,true);
    auto change=[&](const View& v){return different(original,act(v,kinds,*policy));};
    std::cout<<id<<','<<index<<','<<h<<','<<lit.size()<<','<<missed<<','<<extra<<','
             <<shade.size()<<','<<missedDim<<','<<extraDim<<','<<unknown<<','<<fogDiff<<','
             <<changedPile<<','<<wrongZ<<','<<unmapped<<','<<conflict<<','<<badtray<<','<<invalid<<','
             <<!original.empty()<<','<<!observed.empty()<<','<<different(original,observed)<<','
             <<(original!=observed)<<','<<change(fog)<<','<<change(z)<<','<<change(piles)<<','
             <<change(drop)<<','<<change(canonical)<<','<<different(original,current)<<','
             <<different(current,observed)<<','<<(dx!=0||dy!=0)<<','
             <<different(original,horizontal)<<','<<different(original,filtered)<<','
             <<different(original,limited)<<','<<!filtered.empty()<<'\n';
  }
}
