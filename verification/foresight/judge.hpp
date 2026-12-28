// Synthetic training only. Clone the physical scene to label alternative actions.
// Truth, identity mapping and randomization remain on the judge side of the boundary.
#pragma once
#include "observe.hpp"
#include <random>
#include <fstream>
#include <string>
#include <numeric>
#include <tuple>

namespace practice_f {
using namespace foresight;
struct Card {int x,y,z,k,pile=0;};
struct Occlusion {int upper; uint64_t mask;};
struct Scene {
    int n=0;
    Card card[Max];
    std::vector<Occlusion> above[Max];
    std::vector<int> below[Max],screen,high;
    uint32_t shuffleSeed=0;
    static bool touch(const Card& a,const Card& b){
        return std::abs(a.x-b.x)<8&&std::abs(a.y-b.y)<8;
    }
    static uint64_t block(int dx,int dy){
        uint64_t m=0;
        for(int j=std::max(0,dy);j<std::min(8,dy+8);++j)
            for(int i=std::max(0,dx);i<std::min(8,dx+8);++i)m|=uint64_t(1)<<(8*j+i);
        return m;
    }
    explicit Scene(std::istream& in,uint32_t salt):shuffleSeed(salt){
        int x,y,z,k;
        while(in>>x>>y>>z>>k){
            check(n<Max-8&&k>=0&&k<Types,"bad deal");
            card[n++]={x,y,z,k};
        }
        check(n&&n%3==0,"deck size");
        screen.resize(n);std::iota(screen.begin(),screen.end(),0);
        std::sort(screen.begin(),screen.end(),[&](int i,int j){
            return std::tie(card[i].y,card[i].x,i)<std::tie(card[j].y,card[j].x,j);
        });
        high=screen;
        std::stable_sort(high.begin(),high.end(),[&](int i,int j){return card[i].z>card[j].z;});
        for(int i=0;i<n;i++){
            auto a=card[i];
            int runs[4]{};
            for(int j:high){
                auto b=card[j];if(i==j||!touch(a,b))continue;
                check(b.z!=a.z,"deal overlap");
                if(b.z>a.z)above[i].push_back({j,block(b.x-a.x,b.y-a.y)});
                else{
                    below[i].push_back(j);
                    if(b.x==a.x)runs[b.y>a.y]|=1<<std::abs(b.y-a.y);
                    if(b.y==a.y)runs[2+(b.x>a.x)]|=1<<std::abs(b.x-a.x);
                }
            }
            for(int run:runs)card[i].pile=std::max(card[i].pile,std::countr_one(unsigned(run)>>1));
        }
    }
};
struct Mapping {int ids[Max];};
struct World {
    const Scene* deck;
    int8_t color[Max]{},name[Types]{};
    bool gone[Max]{},known[Max]{},lit[Max]{};
    int16_t tray[8]{},shelf[3][2]{},taken[Max]{},height[Max]{};
    int n=0,paid[Types]{},discovered=0,stack[3]{},past=0,held=-1,last=-1;
    int stock=0,hits=0,steps=0;
    bool mixed=false;
    World(const Scene& d,int grants):deck(&d),stock(grants){
        std::fill_n(name,Types,-1);
        for(int i=0;i<d.n;i++){color[i]=d.card[i].k;refresh(i);}
    }
    void refresh(int i){
        if(gone[i]){lit[i]=false;return;}
        uint64_t mask=0;
        for(auto [j,m]:deck->above[i])if(!gone[j])mask|=m;
        lit[i]=!mask;
        if(std::popcount(mask)<=38)known[i]=true;
    }
    int label(int i){
        auto& v=name[int(color[i])];if(v<0)v=discovered++;return v;
    }
    // Reconstruct the public depth only from overlaps of recognized, still-present cards.
    void observe(Seen& s,Mapping& map){
        s.count=0;s.stock=stock;s.mixed=mixed;s.past=past;s.n=n;s.last=last>=0?past-1:-1;s.held=-1;
        std::fill_n(s.out,Types,0);std::fill_n(s.cleared,Types,0);
        int depth[Max]{};
        for(int i:deck->high)if(!gone[i]&&known[i]&&!lit[i])
            for(auto [j,m]:deck->above[i])if(!gone[j]&&known[j]&&!lit[j])
                depth[i]=std::max(depth[i],depth[j]+1);
        auto add=[&](int i,int x,int y,int z,int p,bool light){
            if(i==held)s.held=s.count;
            map.ids[s.count]=i;
            s.tiles[s.count++]={int16_t(x),int16_t(y),int16_t(z),int16_t(label(i)),int16_t(p),int16_t(light)};
        };
        for(int i:deck->screen)if(lit[i]){
            const auto& a=deck->card[i];add(i,a.x,a.y,1000,a.pile,true);
        }
        for(int j=0;j<3;j++){
            if(stack[j]==1)++s.out[label(shelf[j][0])];
            if(stack[j]==2)add(shelf[j][1],1000+16*j,0,2000,-1,true);
        }
        for(int j=0;j<3;j++)if(stack[j]==2)add(shelf[j][0],1000+16*j,0,1999,-1,false);
        for(int i:deck->screen)if(!gone[i]&&known[i]&&!lit[i]){
            const auto& a=deck->card[i];add(i,a.x,a.y,900-depth[i],0,false);
        }
        for(int i=0;i<n;i++)s.bar[i]=label(tray[i]);
        for(int i=0;i<past;i++){
            int j=taken[i];auto c=deck->card[j];s.history[i]={int16_t(c.x),int16_t(c.y),height[i],int16_t(label(j))};
        }
        for(int k=0;k<Types;k++)if(name[k]>=0)s.cleared[int(name[k])]=paid[k];
        s.kinds=std::max(15,discovered);
    }
    int physical(int code,const Mapping& map)const{
        if(code>=0)return map.ids[code];
        for(int j=0;j<3;++j)
            if(stack[j]==1&&name[int(color[shelf[j][0]])]==-1-code)return shelf[j][0];
        throw std::logic_error("missing loose card");
    }
    void tap(int i,bool seventh=false){
        check(i>=0&&i<deck->n,"nonexistent tile");
        held=last=-1;
        if(!gone[i]){
            check(lit[i],"blocked tap");
            gone[i]=true;lit[i]=false;last=i;
            int h=3000;
            for(int j=0;j<past;j++)if(height[j]<h&&Scene::touch(deck->card[taken[j]],deck->card[i]))h=height[j];
            taken[past]=i;height[past++]=h-1;
            for(int j:deck->below[i])refresh(j);
        }else{
            check(!seventh,"revive from shelf");
            int j=0;while(j<3&&(!stack[j]||shelf[j][stack[j]-1]!=i))j++;
            check(j<3,"not on shelf");--stack[j];
        }
        int count=0,at=n;
        for(int j=0;j<n;j++)if(color[tray[j]]==color[i]){count++;at=j+1;}
        if(count==2){
            int p=0;
            for(int j=0;j<n;j++)if(color[tray[j]]!=color[i])tray[p++]=tray[j];
            n=p;hits++;paid[int(color[i])]+=3;last=-1;
        }else{
            for(int j=n;j>at;j--)tray[j]=tray[j-1];tray[at]=i;++n;
        }
        check(seventh?n==7:n<7,"overfilled");steps+=!seventh;
    }
    void use(int item,const int* order=nullptr){
        if(item==M||item==R){
            check(item==M?((stock&Move)&&n>=3&&n<=6):((stock&Life)&&n==7),"invalid removal");
            for(int i=0;i<3;i++){
                check(stack[i]<2,"shelf");shelf[i][stack[i]++]=tray[i];
            }
            n-=3;for(int i=0;i<n;i++)tray[i]=tray[i+3];
            held=last=-1;stock&=~(item==M?Move:Life);
        }else if(item==U){
            check((stock&Undo)&&last>=0&&past>0&&taken[past-1]==last,"invalid undo");
            int j=0;while(j<n&&tray[j]!=last)j++;
            check(j<n,"undo target");--past;--n;
            for(;j<n;++j)tray[j]=tray[j+1];
            gone[last]=false;refresh(last);
            for(int i:deck->below[last])refresh(i);
            held=last;last=-1;stock&=~Undo;
        }else{
            check((stock&Mix)&&item==S,"invalid shuffle");
            int ids[Max],k=0;
            for(int i=0;i<deck->n;i++)if(!gone[i])ids[k++]=i;
            int8_t values[Max];
            if(order){
                for(int i=0;i<k;i++)values[i]=color[ids[order[i]]];
            }else{
                for(int i=0;i<k;i++)values[i]=color[ids[i]];
                std::mt19937 rng(deck->shuffleSeed);
                std::shuffle(values,values+k,rng);
            }
            std::fill_n(known,deck->n,false);
            for(int i=0;i<k;i++){color[ids[i]]=values[i];refresh(ids[i]);}
            mixed=true;held=-1;stock&=~Mix;
        }
    }
    void play(int action,const Mapping& map){
        if(action==M||action==U||action==S)use(action);
        else if(action>=R){tap(physical(action-R,map),true);use(R);}
        else tap(physical(action,map));
    }
    int left()const{return deck->n-3*hits;}
    void audit()const{
        int total[Types]{};
        int status[Max]{},spares=0,live=0;
        for(int i=0;i<deck->n;i++)if(!gone[i]){status[i]++;live++;}
        for(int j=0;j<n;j++)status[tray[j]]++;
        for(int j=0;j<3;j++)for(int k=0;k<stack[j];k++){status[shelf[j][k]]++;spares++;}
        for(int i=0;i<deck->n;i++){
            check(status[i]<=1,"duplicate");total[int(color[i])]+=status[i];
        }
        check(live+spares+n==left()&&deck->n-live==past,"count");
        for(int k=0;k<Types;k++)check(total[k]%3==0,"unbalanced color");
    }
};
} // namespace practice_f
