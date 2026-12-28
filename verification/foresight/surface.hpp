// History-conditioned prediction of the next *new* playable pile face.
// Only a Seen packet and a currently bright pile index are available here.
#pragma once
#include "observe.hpp"

namespace draws {
using namespace foresight;
constexpr int Colors=20,Channels=64;
struct alignas(1) Context {
    int8_t x[Colors][Channels]{};
    static bool pile(const Seen& s,int i){
        return i>=0&&i<s.count&&s.tiles[i].lit&&s.tiles[i].pile>0&&s.tiles[i].x<1000&&i!=s.held;
    }
    void build(const Seen& s,int j){
        check(pile(s,j)&&s.kinds+2<=Colors,"bad prediction request");
        int free[Colors]{},dim[Colors]{},piles[Colors]{},near[Colors]{},shelf[Colors]{};
        int row[Colors]{},column[Colors]{},close[Colors]{},very[Colors]{},other[Colors]{};
        int age[Colors],last[Colors],distance[Colors],first[Colors];
        int past[Colors]{},recent[Colors]{},recent10[Colors]{},recent40[Colors]{},early[Colors]{},local[Colors]{};
        int sameX[Colors]{},cross[Colors]{},visible=0,unknown=0,unsatisfied=0,clusters=0;
        std::fill_n(age,Colors,127);std::fill_n(last,Colors,127);std::fill_n(distance,Colors,127);
        std::fill_n(first,Colors,127);
        const auto& a=s.tiles[j];
        for(int t=0;t<s.count;t++){
            auto b=s.tiles[t];if(b.k<0||b.k>=s.kinds)continue;
            int k=b.k;
            if(b.x>=1000){shelf[k]++;continue;}
            if(b.lit){free[k]++;visible++;}else dim[k]++;
            if(b.pile>0){piles[k]++;clusters++;}
            if(j==t)continue;
            int dx=std::abs(a.x-b.x),dy=std::abs(a.y-b.y);
            row[k]+=dy<=6;column[k]+=dx<=6;
            near[k]+=dx+dy<24;
            close[k]+=dx+dy<12;
            very[k]+=dx+dy<8;
            other[k]+=b.pile>0;
        }
        for(int t=s.past-1;t>=0;t--){
            auto b=s.history[t];int k=b.k;
            if(k<0||k>=s.kinds)continue;
            int ago=s.past-t;
            int dx=std::abs(a.x-b.x),dy=std::abs(a.y-b.y);
            first[k]=std::min(first[k],t/2);age[k]=std::min(age[k],ago);
            past[k]++;recent[k]+=ago<=4;recent10[k]+=ago<=12;recent40[k]+=ago<=36;early[k]+=t<60;
            local[k]+=dx+dy<=12;sameX[k]+=dx<5;
            if(dx+dy<=10)last[k]=std::min(last[k],ago);
            distance[k]=std::min(distance[k],dx+dy);
            cross[k]+=dy<=8&&dx>16;
        }
        for(int k=0;k<s.kinds;k++){
            int sum=s.cleared[k]+s.heldCount(k)+s.out[k]+free[k]+dim[k]+shelf[k];
            unknown+=!sum;unsatisfied+=(3-sum%3)%3;
        }
        for(int k=0;k<s.kinds+2;k++){
            int ctr=s.heldCount(k),now=free[k]+dim[k]+s.out[k]+shelf[k]+ctr;
            int total=now+s.cleared[k],low=(3-total%3)%3;
            int f[Channels]={
                int(k==s.kinds),int(k==s.kinds+1),int(k==a.k),s.mixed,s.n,s.pairCount(),s.kinds,s.past/3,
                s.count,visible,clusters,unknown,unsatisfied,a.pile,std::abs(a.x-28),a.y,
                ctr,s.out[k],shelf[k],free[k],dim[k],piles[k],other[k],free[k]+ctr+s.out[k],
                s.cleared[k]/3,now,total,low,std::max(0,15-total),std::max(0,18-total),total%3,int(total==0),
                int(total>=15),int(total>=18),int(now>=3),int(ctr==2),int(ctr==1),int(ctr+free[k]+s.out[k]==2),
                int(ctr+free[k]+s.out[k]>=3),int(piles[k]>0),row[k],column[k],near[k],close[k],very[k],other[k]*a.pile,
                age[k],last[k],distance[k],first[k],past[k],recent[k],recent10[k],recent40[k],early[k],local[k],
                sameX[k],cross[k],int(age[k]<=3),int(age[k]<=8),int(last[k]<=12),int(early[k]>0),
                int(total==15||total==18),int(!now&&total>0)
            };
            for(int i=0;i<Channels;i++)x[k][i]=int8_t(std::clamp(f[i],-127,127));
        }
    }
};
} // namespace draws
