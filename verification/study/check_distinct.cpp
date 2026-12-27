// Direct checks on two-triple and single-triple public situations.
// The alternative pile and the immediate clearance are separate physical
// cards. No unseen labels are involved in the expected result.
#include "screen.hpp"
#include "gpu/reserve.hpp"
#include <iostream>
#include <vector>
using namespace sheep;
struct Option{int tile;};
int main(){
  int tests=0,yes=0,matches=0,unique=0,six=0;
  for(int full=0;full<=1;++full)
  for(int inTray=0;inTray<2;++inTray)
  for(int front=1;front<=4;++front)
  for(int same=1;same<=3;++same)
  for(int dark=0;dark<=4;++dark)
  for(int dim=0;dim<=3;++dim){
    View v;
    v.bar={0,0,1,1,2};
    if(full)v.bar.push_back(3);
    int alternate=full?0:inTray?2:3;
    int x=0;
    auto add=[&](int t,bool lit,int left=0){
      v.type.push_back(t);v.lit.push_back(lit);v.pile.push_back(left);
      v.pos.push_back({(x%7)*8+(lit?0:4),(x/7)*12,lit?2:1});
      ++x;
    };
    add(0,true);add(alternate,true,4);
    for(int i=1;i<same;i++)add(0,true);
    for(int i=1;i<front;i++)add(full?2:alternate,true);
    int anchor=x;
    for(int i=0;i<dark+dim;i++)add(4+i,true);
    for(int i=0;i<dark+dim;i++){
      auto ref=v.pos[anchor+i];
      v.type.push_back(i<dark?0:alternate);
      v.lit.push_back(false);v.pile.push_back(0);
      v.pos.push_back({ref.x,ref.y+4,1});
    }
    // Only the original bright rows have an offered action.
    std::vector<Option> rank;
    for(int i=0;i<int(v.type.size());++i)if(v.lit[i]&&(!full||v.type[i]==0))rank.push_back({i});
    int h[15]{},l[15]{},p[15]{};
    for(int t:v.bar)h[t]++;
    for(int j=0;j<int(v.type.size());++j)(v.lit[j]?l:p)[v.type[j]]++;
    int groups=0,hits=0;
    bool partner=false;
    for(int t=0;t<15;t++){
      groups+=h[t]+l[t]>=3;hits+=h[t]==2&&l[t]>0;
      partner|=h[t]==1&&l[t]>=2;
    }
    for(int bits=0;bits<16;bits++){
      lane::Reserve r;
      r.horizon=1;r.ready=7;r.flags=15;r.distinct=bits;
      int got=r.nominate(v,15,rank);
      bool ok;
      if(full){
        ok=hits==1&&groups==2&&partner&&!(bits&4);
        six+=ok;
      }else if(h[alternate]+l[alternate]>=3){
        ok=groups==2&&hits==1&&h[alternate]==0;
        if((bits&1)&&(l[0]!=1||p[0]))ok=false;
        if((bits&2)&&(l[alternate]!=3||p[alternate]))ok=false;
        unique+=ok;
      }else{
        ok=groups==1&&p[0]>=2&&l[alternate]+h[alternate]==2&&p[alternate]>=1;
        if((bits&8)&&inTray)ok=false;
        matches+=ok;
      }
      if(got!=(ok?1:-1))throw std::logic_error("alternate incorrectly selected");
      if(got>=0){
        // Both the initial alternative and the original following match,
        // if still needed, must fit in the tray.
        int slots=int(v.bar.size())+1-(h[v.type[got]]==2?3:0);
        if(slots>=7||(!full&&slots+1-3>=7))throw std::logic_error("overflow");
        yes++;
      }
      tests++;
    }
  }
  if(!matches||!six||!unique||yes!=matches+six+unique)return 1;
  std::cout<<tests<<" decisions, "<<yes<<" accepted, "<<matches<<" one group, "
           <<unique<<" two groups, "<<six<<" at six slots\n";
}
