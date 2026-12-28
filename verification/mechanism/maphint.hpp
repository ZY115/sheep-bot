// Optional offline prior. Coordinates and exposure depths only, never face identities.
// Parsed once per process. A new process is used for each target attempt.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <vector>
#include <unordered_map>
namespace prior {
struct Spot {
    int x,y,d,h=1;
    std::vector<int> above;
};
struct Template {
    int mode=0;
    float gain=0;
    std::vector<Spot> cells;
    std::vector<int> order;
    std::unordered_map<int,int> at;
    bool active=false,checked=false;
    static int id(int x,int y,int d){
        if(x<0||x>=100||y<0||y>=88||d<1||d>320)return -1;
        return x+128*(y+128*d);
    }
    Template(){
        const char* value=std::getenv("SHEEP_MAP_HINT");
        if(!value)return;
        std::istringstream s(value);
        int n=0;
        if(!(s>>mode>>gain>>n)||!mode||n<1||n>320||!std::isfinite(gain)||std::abs(gain)>4)return;
        cells.resize(n);
        for(int i=0;i<n;i++){
            auto& t=cells[i];
            if(!(s>>t.x>>t.y>>t.d))return;
            int key=id(t.x,t.y,t.d);
            if(key<0||!at.emplace(key,i).second)return;
            order.push_back(i);
        }
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return cells[i].d>cells[j].d;});
        for(int j:order){
            auto& t=cells[j];
            int before=0;
            for(int i:order)if(i!=j){
                auto& p=cells[i];
                if(std::abs(t.x-p.x)>=8||std::abs(t.y-p.y)>=8)continue;
                if(p.d==t.d)return;
                if(p.d<t.d){
                    t.above.push_back(i);
                    before=std::max(before,p.d);
                    p.h=std::max(p.h,t.h+1);
                }
            }
            if(before+1!=t.d)return;
        }
        checked=true;
    }
    int lookup(int x,int y,int d) const {
        auto f=at.find(id(x,y,d));return f==at.end()?-1:f->second;
    }
    template<class View> void gate(const View& v){
        if(!checked||!v.past.empty()||v.pos.size()<6)return;
        int offer=0,seen=0,hit=0;
        for(auto& p:cells)offer+=p.d==1;
        for(int i=0;i<int(v.pos.size());i++)if(v.lit[i]&&v.pos[i].x<100&&v.pos[i].y<88){
            ++seen;hit+=lookup(v.pos[i].x,v.pos[i].y,1)>=0;
        }
        active=offer==seen&&seen==hit&&seen>=6;
    }
};
inline Template& data(){static Template g;return g;}

struct Memory {
    std::vector<int> hints,extra;
    std::vector<std::array<int,6>> children;
    bool ready=false;
    int mode=0;
    template<class View,class P>
    void read(const View& v,const P& pos,const std::vector<int>& depth,int n,int m) {
        auto& t=data();
        t.gate(v);
        if(!t.active||!t.checked)return;
        mode=t.mode;
        std::array<int,320> state{};
        state.fill(-2);
        hints.assign(m,-1);extra.assign(n,0);children.resize(n);
        for(int i=0;i<m;i++){
            int j=t.lookup(pos[i].x,pos[i].y,depth[i]);
            if(j<0)continue;
            if(state[j]!=-2)return;
            state[j]=(i>=n?-1:i);
            hints[i]=t.cells[j].h;
        }
        // A matched bright position cannot have a still present known blocker.
        for(int i=0;i<int(t.cells.size());i++){
            if(state[i]<0||!v.lit[state[i]])continue;
            for(int j:t.cells[i].above)if(state[j]!=-1)return;
        }
        ready=true;
        if(!(mode&6))return;
        for(int i:t.order){
            if(state[i]!=-2)continue;
            int sole=-1;
            for(int j:t.cells[i].above){
                if(state[j]==-1)continue;
                if(state[j]<0||!v.lit[state[j]]||sole>=0){sole=-1;break;}
                sole=state[j];
            }
            if(sole>=0&&v.pile[sole]<=0&&extra[sole]<6)
                children[sole][extra[sole]++]=t.cells[i].h;
        }
    }
    int height(int i,int estimate)const{
        if(!ready||!(mode&1)||hints[i]<0)return estimate;
        return mode&8?(estimate+hints[i]+1)/2:hints[i];
    }
    template<class A> void augment(int i,A& a)const{
        if(!ready||!(mode&2))return;
        for(int k=0;k<extra[i]&&a.n<6;k++){
            int j=a.n++;
            a.blockers[j]=1;a.visible[j]=0;a.label[j]=-1;a.childH[j]=children[i][k];
        }
    }
    template<class P,class Scores>
    void promote(const P& legal,Scores& scores,int slots)const{
        if(!ready||!(mode&4)||slots>=6)return;
        for(int j=0;j<int(legal.size());j++)
            scores[j]+=data().gain*float(std::min(2,extra[legal[j]]));
    }
};
} // namespace prior
