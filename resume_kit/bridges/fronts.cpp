// Permit up to two cards to remain in the tray after the specified triples.
// Reuse the public dependency graph, not the closed-set enumeration.
#include "../closures/peaks.cpp"

namespace {
using namespace firstlook;
constexpr int Width=3*7;

struct Bridge:Planner {
    int limit;
    Mask low[K]{},whole=0;
    void record(int d,int count,Mask cov,Mask waste,unsigned goals) {
        // There may be blockers whose color is not a goal. They must not
        // accidentally form an additional group, nor add to a paid color.
        Mask excluded=0;
        for(unsigned bits=goals;bits;bits&=bits-1)
            excluded|=colors[std::countr_zero(bits)];
        if(waste&excluded)return;
        for(Mask t=waste;t;){
            int k=kind[pop(t)];
            if(hand[k]+size(colors[k]&waste)>=3)return;
            t&=~colors[k];
        }
        Mask inside=cov&ready;
        Mask outside=0;
        int extra=size(waste);
        if(extra<2) {
            outside=ready&~(cov|excluded|whole);
            for(Mask t=waste;t;){
                int k=kind[pop(t)];
                if(hand[k]+size(colors[k]&waste)==2)outside&=~colors[k];
            }
        }
        if(!(outside|inside))return;
        // Evaluate all orders independently. For one fixed order, at the
        // first prefix attaining its peak the chosen tap must already have
        // been covered, or its occupancy cost will be one slot higher.
        int order[3]={0,1,2};
        int best=8;
        Mask cheap=0;
        do {
            int peak=-100;
            Mask now=0,early=0;
            for(int j=0;j<d;++j) {
                now|=picked[order[j]];
                int height=bar+size(now)-1-3*j;
                if(height>peak) {peak=height;early=now;}
            }
            if(peak>best)continue;
            if(peak<best){best=peak;cheap=0;}
            cheap|=early;
        } while(std::next_permutation(order,order+d));
        if(best>6)return;
        ++allowed;
        auto emit=[&](Mask start,int debt,int peak){
            if(peak>6)return;
            int index=7*debt+count;
            while(start){
                int i=pop(start);
                auto& low=dest[i*Width+index];
                if(peak<low)low=(unsigned char)peak;
            }
        };
        emit(inside&cheap,extra,best);
        emit(inside&~cheap,extra,best+1);
        emit(outside,extra+1,best+1);
    }

    bool walk(int n,int until,Mask taken,Mask covered,unsigned goals,int credits) {
        for(int k=until-1;k>=0;--k){
            for(auto& p:matches[k]){
                if(++explored>260000)return false;
                unsigned paid=goals|(1u<<k);
                Mask all=taken|p.take, nodes=covered|p.cover;
                Mask waste=nodes&~all;
                int remaining=limit-n-1;
                int leftover=size(waste);
                if(leftover>2+3*remaining||size(waste&~low[k])>2)continue;
                if(waste&colors[k])continue;
                int value=credits+hand[k];
                picked[n]=p.cover;
                if(leftover<=2)record(n+1,value,nodes,waste,paid);
                if(remaining&&!walk(n+1,k,all,nodes,paid,value))return false;
            }
        }
        return true;
    }

    bool solve(int d) {
        limit=d;
        // At most d goal colors and two other colors. Prepare enough
        // individual packets for these possibilities before composing.
        quota=d+2;
        for(int k=0;k<K;++k) {
            if(k)low[k]=low[k-1]|colors[k-1];
            if(hand[k]==2)whole|=colors[k];
            if(!split(k,3-hand[k],colors[k],0,0))return false;
        }
        return walk(0,K,0,0,0,0);
    }
};
}

API int bridge_table(int depth,int n,int len,const int* tray,const int* rows,
                     unsigned char* out,int* info) {
    if(depth<1||depth>3||!tray||!rows||!out||!info)return -1;
    try {
        Bridge p;
        if(!p.build(n,len,tray,rows,4))return -1;
        std::fill_n(out,n*Width,255);
        p.dest=out;
        bool ok=p.solve(depth);
        info[0]=p.packets;info[1]=p.explored;info[2]=p.allowed;
        return ok?0:1;
    }catch(...){return -2;}
}
