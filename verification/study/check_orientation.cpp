// Check the mapping, history and reset properties under D4, translation,
// random enumeration of the tiles, and an arbitrary renaming of the suits.
#include "screen.hpp"
#include "gpu/trail.hpp"
#include <iostream>
#include <random>
using namespace sheep;
using namespace lane;
void require(bool ok){if(!ok)throw std::logic_error("frame projection");}
using Signature=std::vector<std::array<int,6>>;
struct Camera {
  int a,b,c,d,ex,ey;
  std::array<int,15> rename;
  Pos mark(Pos p,int inset=0)const{
    int dx=a*p.x+b*p.y+ex+(a+b<0?inset:0);
    int dy=c*p.x+d*p.y+ey+(c+d<0?inset:0);
    return {dx,dy,p.z};
  }
};
int main(int argc,char**argv){
  int num=argc>1?std::stoi(argv[1]):4000;
  std::mt19937 rng(31712156);
  int checks=0,restarts=0;
  // Camera axes are sampled independently of the policy implementation.
  const int axes[][4]={{1,0,0,1},{1,0,0,-1},{-1,0,0,1},{-1,0,0,-1},
                       {0,1,1,0},{0,1,-1,0},{0,-1,1,0},{0,-1,-1,0}};
  for(int g=0;g<num;++g){
    int n=12+int(rng()%23);
    std::vector<Pos> p;
    std::vector<int> suit(n),bright(n),pile(n);
    std::vector<int> ids(14*19);std::iota(ids.begin(),ids.end(),0);std::shuffle(ids.begin(),ids.end(),rng);
    for(int i=0;i<n;++i){
      p.push_back({4*(ids[i]%14),4*(ids[i]/14),1000});
      suit[i]=rng()%15;bright[i]=i<5||rng()%2;
      if(!bright[i])p[i].z-=100;
      pile[i]=bright[i]?rng()%4:0;
    }
    if(g%3==0){ // mirror-symmetric geometry with asymmetric equality pattern
      for(int i=0;i<n;++i){
        p[i]={i%2?48:0,4*(i/2),1000};
        bright[i]=1;pile[i]=0;
      }
      suit[0]=suit[2]=suit[4]=0;suit[1]=1;suit[3]=2;suit[5]=3;
    }
    Signature refs[4];
    for(int symmetry=0;symmetry<8;++symmetry){
      auto a=axes[symmetry];
      Camera screen{a[0],a[1],a[2],a[3],80+int(rng()%11),80+int(rng()%15)};
      std::iota(screen.rename.begin(),screen.rename.end(),0);
      std::shuffle(screen.rename.begin(),screen.rename.end(),rng);
      Trail trail;
      for(int t=0;t<4;++t){
        View r;
        std::vector<int> enumeration(n-t);
        std::iota(enumeration.begin(),enumeration.end(),t);
        std::shuffle(enumeration.begin(),enumeration.end(),rng);
        for(int i:enumeration){
          r.pos.push_back(screen.mark(p[i]));r.type.push_back(screen.rename[suit[i]]);
          r.pile.push_back(pile[i]);r.lit.push_back(bright[i]);
          auto f=screen.mark({p[i].x+4,p[i].y,0},4);r.fog.push_back({f.x,f.y});
        }
        for(int i=0;i<t;++i){r.past.push_back(screen.mark(p[i]));r.pastType.push_back(screen.rename[suit[i]]);}
        Signature current;
        std::vector<int> map;
        View out;
        auto& f=trail.frame;
        require(f.project(r,1,out,map));
        require(f.reset==(t==0));
        for(int j=0;j<n-t;++j){
          int global=enumeration[map[j]];
          require(out.type[j]==screen.rename[suit[global]]&&out.lit[j]==bright[global]&&out.pile[j]==pile[global]);
          auto q=out.pos[j];
          current.push_back({q.x,q.y,q.z,global,out.pile[j],out.lit[j]});
        }
        for(auto q:out.past)current.push_back({q.x,q.y,q.z,-1,0,0});
        for(auto xy:out.fog)current.push_back({xy[0],xy[1],0,-2,0,0});
        if(!symmetry)refs[t]=current;
        else require(refs[t]==current);
        f.remember(r,int(std::find(enumeration.begin(),enumeration.end(),t)-enumeration.begin()));
        if(t==1)trail.drop();
        if(t==3){
          for(int extra=0;extra<2;++extra){
            r.past.push_back(screen.mark(p[t+extra]));r.pastType.push_back(screen.rename[suit[t+extra]]);
          }
          require(f.project(r,1,out,map)&&f.reset);
          ++restarts;
        }
        ++checks;
      }
    }
  }
  std::cout<<num<<" layouts, "<<checks<<" observations, "<<restarts<<" discontinuities verified\n";
}
