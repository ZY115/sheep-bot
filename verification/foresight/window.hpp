// Compare what happens to the ordered front three if we tap now and
// retain the option to move, or pay for Move before the next exposure.
// All fields are computed on the current public blocker graph.
#pragma once
#include "expanded.hpp"

namespace movement {
using namespace recovery;
constexpr int Wide=response::Wide+192;

inline bool samePosition(const State& a,const State& b){
    if(a.n!=b.n||a.landed!=b.landed||a.live!=b.live||a.stock!=b.stock)return false;
    return std::equal(a.tray,a.tray+a.n,b.tray)&&std::equal(a.spare,a.spare+Types,b.spare);
}

struct Outlook {
    float x[16]{};
    Outlook()=default;
    Outlook(const Graph& g,const State& s,int cap=192){
        auto e=exits(g,s,4,cap);
        int lit[Types]{},all[Types]{};
        Mask light=g.bright(s);
        for(Mask m=s.live;m;){
            int i=pop(m),t=s.face[i];
            lit[t]+=!!(bit(i)&light);++all[t];
        }
        x[0]=s.n;x[1]=s.landed;x[2]=e.depth;x[3]=e.all%8;
        x[4]=std::min(16,e.ways);x[5]=e.different;x[6]=e.length;
        x[7]=e.visible>0;x[8]=e.capped;x[9]=s.last>=0&&s.n>=3&&(s.stock&Undo);
        for(int t=0;t<g.kinds;t++){
            int count=s.cnt[t],free=s.table(t)+lit[t],known=all[t]+s.table(t);
            x[10]+=count==2;
            x[11]+=count==2&&free;
            x[12]+=count&&count+free>=3;
            x[13]+=count&&count+known<3;
            x[14]+=s.table(t)>0&&count+free>=3;
            x[15]+=s.table(t)>0&&count+known<3;
        }
    }
    int score()const{return int((x[1]+x[2])*8+x[3]);}
    void put(float* dst)const{std::copy_n(x,16,dst);}
};

struct Comparison {
    State now,later;
    Outlook early,late;
    bool mayDefer=false,same=false;
    Comparison(const Graph& g,const State& s,const State& moved,int a):now(moved),later(s){
        g.advance(now,a);
        g.advance(later,a);
        mayDefer=later.n>=3;
        if(mayDefer)g.advance(later,M);
        early=Outlook(g,now);
        same=mayDefer&&samePosition(now,later);
        if(same){
            late=early;
            late.x[9]=later.last>=0&&later.n>=3&&(later.stock&Undo);
        }else late=Outlook(g,later);
    }
    void put(float* z)const{
        z[0]=1;z[1]=mayDefer;z[2]=same;z[3]=early.score()-late.score();
        z[4]=now.last>=0&&later.last<0;z[5]=early.x[9]-late.x[9];
        z[6]=now.landed-later.landed;z[7]=early.x[11]-late.x[11];
        early.put(z+8);late.put(z+24);
    }
};

struct Expand:response::Expand {
    const Order& order;
    State moved;
    float shared[64]{};
    Comparison* path(int a)const{return tracks[a+Types].get();}
    std::unique_ptr<Comparison> tracks[64+Types];
    bool available;
    Expand(const Seen& obs,const Position& pos,const Order& o,const draws::Model& net,const int16_t* raw):
        response::Expand(obs,pos,o,net,raw),order(o),moved(p.s),available(p.eligible(M)){
        const auto& g=p.g;
        const auto& root=p.s;
        auto z=shared;
        z[0]=available;z[1]=p.eligible(U);z[2]=p.eligible(S);
        z[3]=root.n==6;z[4]=root.n==5;z[5]=root.n==4;
        for(int j=0;j<root.n;++j){
            int t=root.tray[j],front=j<3?0:1;
            z[6+front]+=root.cnt[t]==2;
            z[8+front]+=root.cnt[t]+p.light[t]>=3;
            z[10+front]+=p.total[t]<3;
            z[12+front]+=p.light[t]==0;
            z[14+front]+=p.pile[t]>0;
        }
        if(!available)return;
        g.advance(moved,M);
        Outlook base(g,moved,512);
        base.put(z+16);
        z[32]=root.n>3&&root.tray[2]==root.tray[3];
        z[33]=base.score()-p.e.all;
        // Every currently eligible tap is also eligible immediately after M.
        // A follow-up beginning with an unblocked held tile or a spare may
        // appear only in the paid branch. Track these separately.
        p.each([&](int a){
            if(resource(a))return;
            auto& link=tracks[a+Types];
            link=std::make_unique<Comparison>(g,root,moved,a);
            auto& h=*link;
            bool pile=a>=0&&g.pos[a].pile>0;
            int diff=h.early.score()-h.late.score();
            z[34]++;z[35]+=h.same;z[36]+=h.mayDefer;z[37]+=h.same&&pile;
            z[38]+=diff>0;z[39]+=diff<0;
            z[40]=std::max(z[40],float(h.early.score()));
            z[41]=std::max(z[41],float(h.late.score()));
            z[42]+=h.early.x[9]>h.late.x[9];z[43]+=h.early.x[9]>h.late.x[9]&&pile;
            z[44]+=h.early.x[2]>0;z[45]+=h.late.x[2]>0;
            z[46]+=h.early.x[7];z[47]+=h.late.x[7];
            if(pile){
                z[48]=std::max(z[48],float(h.early.score()));
                z[49]=std::max(z[49],float(h.late.score()));
                z[50]+=h.early.x[2]>0;z[51]+=h.late.x[2]>0;
            }
            if(a==o.begin){
                z[52]=h.same;z[53]=diff;z[54]=h.early.score();z[55]=h.late.score();
                z[56]=h.early.x[9];z[57]=h.late.x[9];z[58]=h.mayDefer;z[59]=1;
            }
        });
        auto newOption=[&](int a){
            State spare=moved;
            g.advance(spare,a);
            Outlook h(g,spare);
            z[60]=std::max(z[60],float(h.score()));
            z[61]+=h.x[2]>0;z[62]+=h.x[7];z[63]++;
        };
        for(int t=0;t<g.kinds;t++)if(moved.spare[t]&&!root.spare[t])newOption(-1-t);
        if(root.n==6||root.held>=0){
            for(Mask m=p.open;m;){
                int i=pop(m);
                if(!p.eligible(i))newOption(i);
            }
        }
    }

    void features(int a,int worlds,int paths,float* x)const{
        response::Expand::features(a,worlds,paths,x);
        auto z=x+response::Wide;
        std::copy_n(shared,64,z);z+=64;
        std::fill_n(z,128,0.f);
        const auto& g=p.g;
        const auto& s=p.s;
        State q=s;
        g.advance(q,a);
        const bool card=!resource(a);
        const int t=card?g.color(s,a):-1;
        if(available&&card)path(a)->put(z);
        if(available&&a==M&&shared[59])path(order.begin)->put(z);
        if(card){
            for(int j=0;j<s.n;j++){
                int i=j<3?0:1;
                if(s.tray[j]==t)z[40+i]++;
                z[42+i]+=p.total[int(s.tray[j])]%3==0;
            }
            z[44]=s.cnt[t]==2;
            z[45]=q.n==6&&q.cnt[t]==1;
            z[46]=q.n>=3&&(q.stock&Move);
            z[47]=q.last>=0&&q.n>=3&&(q.stock&Undo);
        }
        // For S the stored faces of main cards no longer describe a route.
        // Only pre-wash distribution estimates survive that transition.
        if(a!=S){
            Outlook(g,q).put(z+48);
            if((q.stock&Move)&&q.n>=3){
                State r=q;g.advance(r,M);
                Outlook(g,r).put(z+64);
                z[112]=1;
            }
            if((q.stock&Undo)&&q.last>=0&&q.n>=3){
                State r=q;g.advance(r,U);
                Outlook(g,r).put(z+80);
                z[113]=1;
                if((r.stock&Move)&&r.n>=3){
                    g.advance(r,M);
                    Outlook(g,r).put(z+96);
                    z[114]=1;
                }
            }
        }
        State post=a==S?s:q;
        if(post.stock&Mix){
            float b[16]{};
            Bag(g,post,card&&q.landed?t:-1).describe(g,post,b);
            z[115]=b[14];z[116]=b[15];
            if(post.n>=3&&(post.stock&Move)){
                g.advance(post,M);
                std::fill_n(b,16,0.f);
                Bag(g,post,card&&q.landed?t:-1).describe(g,post,b);
                z[117]=b[14];z[118]=b[15];
            }
        }
        z[119]=a==M;z[120]=a==U;z[121]=a==S;
        z[122]=a>=R;z[123]=card;
        z[124]=z[50]>0&&z[51]<2;
        z[125]=z[50]+z[49];
        z[126]=z[125]-p.e.depth;
        z[127]=card&&a>=0&&g.pos[a].pile>0&&q.last==a;
    }
};
} // namespace movement
