// Ordinary moves until H groups. No template, resource policy or random source.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace firstlook {
using Mask=__uint128_t;
using U64=uint64_t;
constexpr int Max=128, K=24, H=3, Missing=8;
inline void check(bool ok,int line=__builtin_LINE()){
    if(!ok)throw std::runtime_error("invalid search state at line "+std::to_string(line));
}
inline Mask bit(int i){return Mask(1)<<i;}
inline int size(Mask m){return std::popcount(U64(m))+std::popcount(U64(m>>64));}
inline int pop(Mask& m){
    int i=U64(m)?std::countr_zero(U64(m)):64+std::countr_zero(U64(m>>64));
    m&=m-1;
    return i;
}
struct Record {
    int best[H+1]={Missing,Missing,Missing,Missing};
    int visited=0;
    bool complete=true;
    int groups()const{
        for(int j=H;j>0;--j)if(best[j]!=Missing)return j;
        return 0;
    }
};
struct Graph {
    // need includes the card and every mandatory predecessor. Forbidden cards are never included.
    int n=0,kinds=0;
    Mask all=0,need[Max]{},group[K]{};
    int face[Max]{};
    void add(int k,Mask before){
        check(k>=0&&k<kinds&&n<Max);
        need[n]=before|bit(n);
        group[k]|=bit(n);
        all|=bit(n);
        face[n++]=k;
    }
    void kill(int i){all&=~bit(i);group[face[i]]&=~bit(i);}
    void shrink(int limit){
        while(n>limit){
            --n;
            kill(n);
        }
    }
};
struct Search {
    const Graph& g;
    int initial[K]{};
    Mask seen[64]{};
    Record r{};
    int horizon=0,cap=0;
    bool quit=false;
    int hand(int k,Mask used)const{return (initial[k]+size(used&g.group[k]))%3;}
    void visit(Mask used,int slots,int made){
        if(made>0)r.best[made]=std::min(r.best[made],slots);
        if(made>=horizon)return;
        // An exact key only. A collision merely discards the old entry.
        if(used){
            int bucket=int((U64(used^(used>>64))*0x9e3779b97f4a7c15ULL)>>58);
            if(seen[bucket]==used)return;
            seen[bucket]=used;
        }
        if(++r.visited>cap){r.complete=false;quit=true;return;}
        const int room=7-slots;
        auto take=[&](Mask add){
            int payments=0;
            for(Mask m=add;m;){
                int k=g.face[pop(m)];
                payments+=(hand(k,used)+size(add&g.group[k]))/3;
                if(payments>1)return;
                m&=~g.group[k];
            }
            // A closure containing two completions can be split at the first one.
            // We will visit its own (smaller) closure and then the rest.
            if(payments==1)visit(used|add,slots+size(add)-3,made+1);
        };
        for(int k=0;k<g.kinds&&!quit;k++){
            Mask a=g.group[k]&~used;
            int req=3-hand(k,used);
            if(req>room||size(a)<req)continue;
            while(a&&!quit){
                int i=pop(a);
                Mask u=g.need[i]&~used;
                if(size(u)>room)continue;
                if(req==1){take(u);continue;}
                for(Mask b=a;b&&!quit;){
                    int j=pop(b);
                    Mask v=u|(g.need[j]&~used);
                    if(size(v)>room)continue;
                    if(req==2){take(v);continue;}
                    for(Mask c=b;c&&!quit;){
                        int l=pop(c);
                        Mask w=v|(g.need[l]&~used);
                        if(size(w)<=room)take(w);
                    }
                }
            }
        }
    }
    // For a prescribed first move, the initial hand already includes the card.
    // 'used' holds it for geometry, but it must not be counted twice in hand().
    Record run(const int* counts, int first=-1, int hit=0,int levels=H,int limit=2048){
        check(levels>=1&&levels<=H);
        horizon=levels;cap=limit;
        int slots=0;
        for(int k=0;k<g.kinds;k++){
            initial[k]=counts[k];slots+=initial[k];
        }
        check(slots>=0&&slots<=6);
        if(first>=0)initial[g.face[first]]=(initial[g.face[first]]+2)%3;
        visit(first<0?Mask(0):bit(first),slots,hit);
        return r;
    }
};
struct Tray {
    int n=0,suit[6]{},count[K]{};
    void give(int k){
        check(k>=0&&k<K&&n<6&&count[k]<2);
        suit[n++]=k;
        ++count[k];
    }
    bool tap(int k){
        if(count[k]==2){
            int left=0;
            for(int j=0;j<n;++j)if(suit[j]!=k)suit[left++]=suit[j];
            n=left;count[k]=0;
            return true;
        }
        if(!count[k]){give(k);return false;}
        check(n<6);
        int loc=0;
        while(suit[loc]!=k)++loc;
        for(int i=n;i>loc+1;--i)suit[i]=suit[i-1];
        suit[loc+1]=k;count[k]++;n++;
        return false;
    }
    // For sequences using a single immediate move-out, keep exact tray order.
    Tray move(Graph& g)const{
        check(n>=3);
        for(int i=0;i<3;++i)g.add(suit[i],0);
        Tray next;
        for(int i=3;i<n;i++)next.give(suit[i]);
        return next;
    }
};
inline Record inspect(const Graph& g,const Tray& tray,int i,int levels=H,int cap=2048){
    Tray t=tray;
    bool paid=t.tap(g.face[i]);
    return Search{g}.run(t.count,i,paid,levels,cap);
}
inline Record after_move(Graph& g,const Tray& tray,int i,int cap=2048){
    Tray t=tray;
    if(t.tap(g.face[i])||t.n<3)return {};
    int limit=g.n;
    Tray after=t.move(g);
    Record r=Search{g}.run(after.count,i,0,H,cap);
    g.shrink(limit);
    return r;
}
}  // namespace firstlook
