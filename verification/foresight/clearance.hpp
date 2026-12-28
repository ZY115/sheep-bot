// A mask is a set of already consumed public cards. Its tray counts are
// determined modulo three. Different orders that reach the same set can share work.
#pragma once
#include "observe.hpp"

namespace foresight {
using joint::Mask;using joint::pop;using joint::bit;using joint::size;
using joint::Graph;using joint::State;
struct Exit {
    int length=0,slots=0,all=0,visible=0,different=0,ways=0,depth=0;
    bool capped=false;
};
struct Closure {
    int n=0,kinds=0,held=-1,start=0;
    Mask all=0,bright=0,main=0,piles=0,denied=0,group[Types]{},needs[64]{};
    int tint[64]{},initial[Types]{};
    int budget=0,goal=0;
    Exit root{};
    // A small exact-key transposition table. A collision only discards a hit.
    Mask keys[128]{};
    bool valid[128]{};
    int value[128]{};
    void attach(int k,int above=-1){
        check(n<64,"closure capacity");
        if(above>=0)needs[n]=bit(above);
        tint[n]=k;all|=bit(n);group[k]|=bit(n);n++;
    }
    void load(const Graph& g,const State& s){
        n=g.count;kinds=g.kinds;all=s.live;held=s.held;start=s.n;main=g.main;
        denied=g.never&all;
        for(Mask m=all;m;){
            int i=pop(m);tint[i]=s.face[i];
            group[tint[i]]|=bit(i);needs[i]=g.above[i]&all;
            if(g.pos[i].pile>0)piles|=bit(i);
        }
        for(int k=0;k<kinds;k++){
            initial[k]=s.cnt[k];
            for(int j=0;j<s.spare[k];j++)attach(k);
        }
        for(int j=0;j<3;j++)if(s.cover[j]>=0){
            attach(s.cover[j]);
            if(s.buried[j]>=0)attach(s.buried[j],n-1);
        }
        // Transitive closure of known blockers. An unseen blocker is never
        // assumed to disappear just because reachable cards are taken.
        for(Mask m=all;m;){
            int i=pop(m);Mask todo=needs[i];
            if(!todo)bright|=bit(i);
            while(todo){
                int j=pop(todo);
                todo|=needs[j]&~needs[i];needs[i]|=needs[j];
            }
            if(needs[i]&g.never)denied|=bit(i);
        }
        bright&=~denied;
    }
    // Return 8 * groups cleared plus the free ordinary slots at stopping.
    // Enumerate closure sets, not permutations. Stop only at a completed group.
    int run(Mask done,int slots,int made,bool rootNode){
        const int index=int((done*0x9e3779b97f4a7c15ULL)>>57);
        if(!rootNode&&valid[index]&&keys[index]==done)return value[index];
        if(budget<=0){root.capped=true;return 8*made+6-slots;}
        int best=8*made+6-slots;
        int room=7-slots;
        bool cut=false;
        Mask live=all&~done&~denied;
        int kindsHit=0;
        auto test=[&](Mask add){
            if(size(add)>room)return;
            if(rootNode&&held>=0&&!(add&bright&~bit(held)))return;
            if(--budget<0){root.capped=true;cut=true;return;}
            int cleared=0;
            for(Mask t=add;t;){
                auto k=tint[std::countr_zero(t)];
                int a=(initial[k]+size(group[k]&done))%3;
                cleared+=(a+size(group[k]&add))/3;
                t&=~group[k];
            }
            if(!cleared)return;
            const int length=size(add),left=slots+length-cleared*3;
            if(rootNode){
                ++root.ways;
                if(!root.length||length<root.length)root.length=length;
                if(!(add&~bright))++root.visible;
                root.slots=std::max(root.slots,6-left);
            }
            const int after=made+cleared;
            int q=8*after+6-left;
            if(after<goal&&budget>0)q=run(done|add,left,after,false);
            else if(after<goal)root.capped=true;
            best=std::max(best,q);
            if(!rootNode&&best>=8*goal+6)cut=true;
        };
        for(int req=1;req<=std::min(room,3)&&!cut;req++){
            for(int k=0;k<kinds&&!cut;k++){
                Mask a=live&group[k];
                if(size(a)<req||3-(initial[k]+size(done&group[k]))%3!=req)continue;
                const int old=root.ways;
                while(a&&!cut){
                    int i=pop(a);Mask ai=bit(i)|(needs[i]&~done);
                    if(size(ai)>room)continue;
                    if(req==1){test(ai);continue;}
                    for(Mask b=a;b&&!cut;){
                        int j=pop(b);Mask aj=ai|bit(j)|(needs[j]&~done);
                        if(size(aj)>room)continue;
                        if(req==2){test(aj);continue;}
                        for(Mask c=b;c&&!cut;){
                            int l=pop(c);test(aj|bit(l)|(needs[l]&~done));
                        }
                    }
                }
                if(rootNode&&root.ways>old)++kindsHit;
            }
        }
        if(rootNode)root.different=kindsHit;
        if(!root.capped){keys[index]=done;valid[index]=true;value[index]=best;}
        return best;
    }
    Exit inspect(const Graph& g,const State& s,int horizon,int cap){
        load(g,s);budget=cap;goal=horizon;
        root.all=run(0,start,0,true);
        root.depth=root.all/8;
        return root;
    }
};
inline Exit exits(const Graph& g,const State& s,int horizon=3,int cap=256){
    return Closure{}.inspect(g,s,horizon,cap);
}
} // namespace foresight
