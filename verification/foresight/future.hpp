// A public root and independent hypothetical continuations. The follower is
// deliberately separated from the sampler. Observations are revealed AFTER each tap.
#pragma once
#include "inputs.hpp"
#include <limits>
namespace forecast {
using namespace foresight;
using joint::Move; using joint::Undo; using joint::Mix; using joint::Life;
constexpr int WidthSim=64;
constexpr int Hold=-999;
struct Dice {
    uint32_t z;
    uint32_t next(){z^=z<<13;z^=z>>17;z^=z<<5;return z;}
    int below(int n){return int((uint64_t(next())*uint32_t(n))>>32);}
};
// Use the congruence of each color count, plus independent capacity hypotheses.
// No total card count or dealing rule is supplied by the environment.
struct Pool {
    Dice flip,draw,wash;
    int count=0;
    int8_t cards[Types*24+64];
    Pool(const Position& p,int scenario,int regime):
        flip{0x819cc35bu+uint32_t(scenario)*232403u},draw{0x197a4eabu+uint32_t(scenario)*894721u},
        wash{0x629832abu+uint32_t(scenario)*168409u}{
        auto b=Bag(p.g,p.s);
        int expected=regime==0?15:18;
        for(int t=0;t<p.g.kinds;t++){
            int need=b.minimum[t]+std::max(0,expected-b.total[t]-b.minimum[t]);
            for(int j=0;j<need;j++)cards[count++]=int8_t(t);
        }
    }
    int take(Dice& rng){
        if(!count)return -1;
        int a=rng.below(count),t=cards[a];cards[a]=cards[--count];return t;
    }
    void mix(const Graph& g,State& s){
        Mask board=s.live&g.main;
        for(Mask m=board;m;)cards[count++]=s.face[pop(m)];
        while(board){int i=pop(board);s.face[i]=int8_t(take(wash));}
    }
    // A counted pile almost always produces one playable card. A normal
    // uncovered spot may reveal a new bright tile in a minority of cases.
    void show(Graph& g,State& s,int i,int style){
        if(!count||i<0||i>=g.count||!(g.main&bit(i))||g.count>=58)return;
        auto pos=g.pos[i];
        if(pos.pile<0)return;
        Mask lower=g.under[i]&s.live;
        // A previously observed child stays in the graph after an undo.
        if(pos.pile>0&&lower)return;
        bool reveal=pos.pile>0;
        if(!reveal&&!lower&&style){
            int odds=pos.y>=52?(std::abs(pos.x-28)<16?90:3):20;
            reveal=flip.below(1000)<odds;
        }
        if(!reveal)return;
        const int j=g.count++;
        g.pos[j]={pos.x,pos.y,pos.z-1,std::max(0,pos.pile-1),true};
        g.main|=bit(j);
        g.link(i,j);
        s.face[j]=int8_t(take(draw));s.live|=bit(j);
    }
    void step(Graph& g,State& s,int a,int style){
        if(a==M)check((s.stock&Move)&&s.n>=3,"hypothetical move");
        else if(a==S)check(s.stock&Mix,"hypothetical shuffle");
        else if(a==U)check((s.stock&Undo)&&s.last>=0,"hypothetical undo");
        else{
            int i=a>=R?a-R:a;
            if(i<0)check(i>=-g.kinds&&s.spare[-i-1]>0,"hypothetical shelf");
            else if(i>=64)check(i<67&&s.cover[i-64]>=0,"hypothetical slot");
            else check((s.live&bit(i))&&i!=s.held&&!(g.never&bit(i))&&!(g.above[i]&s.live),"hypothetical tap");
            check(a>=R?((s.stock&Life)&&s.n==6&&s.cnt[g.color(s,i)]!=2):
                s.n<6||s.cnt[g.color(s,i)]==2,"hypothetical overflow");
        }
        if(a>=R){
            // A count-only shelf has no visible column order. Marginalize
            // over the feasible placements, including empty columns.
            g.advance(s,a);
            for(int j=2;j>0;--j)std::swap(s.buried[j],s.buried[flip.below(j+1)]);
            show(g,s,a-R,style);
        }else{
            g.advance(s,a);
            if(a==S)mix(g,s);
            else if(a>=0&&a<64)show(g,s,a,style);
        }
    }
};

inline int code(const Graph& g,const State& s,int i){
    if(i<g.count)return i;
    i-=g.count;
    for(int k=0;k<g.kinds;k++){
        if(i<s.spare[k])return -1-k;
        i-=s.spare[k];
    }
    for(int j=0;j<3;j++)if(s.cover[j]>=0){
        if(i==0)return 64+j;
        --i;if(s.buried[j]>=0)--i;
    }
    return Hold;
}

// Greedy continuation within one sampled board. It sees only today's
// revealed faces, blockers, inventory and tray. Its ranking may not inspect
// unobserved draws, the scenario number or a future shuffle.
struct Follow {
    const Graph& g;
    const State& s;
    Closure c{};
    int best=Hold,backup=Hold,life=Hold;
    int cost=99999,quality=-99999,revival=-99999;
    int profile;
    explicit Follow(const Graph& tree,const State& state,int style):g(tree),s(state),profile(style){
        c.load(g,s);
    }
    int opens(int i)const{
        if(i>=g.count)return 0;
        int amount=0;
        for(Mask m=g.under[i]&s.live;m;){
            int j=pop(m);
            if((g.above[j]&s.live)==bit(i)&&!(g.never&bit(j)))++amount;
        }
        return amount;
    }
    void consider(Mask path,int target){
        if(size(path)>7-s.n)return;
        Mask free=path&c.bright;
        if(s.held>=0)free&=~bit(s.held);
        while(free){
            int i=pop(free),k=c.tint[i],a=code(g,s,i);
            int rate=100*size(path)-8*opens(i)-6*int(s.cnt[k])-4*bool(c.piles&bit(i))
                    -2*(k==target)+3*(a<0||a>=64);
            if(rate<cost){best=a;cost=rate;}
        }
    }
    void make(){
        int room=7-s.n;
        // Enumerate blocker closures for the shortest next group.
        for(int req=1;req<=std::min(3,room);req++){
            if(cost<100*req-50)break;
            for(int t=0;t<g.kinds;t++){
                if(s.cnt[t]+req!=3)continue;
                Mask m=c.group[t]&~c.denied;
                if(size(m)<req)continue;
                while(m){
                    int i=pop(m);Mask ai=bit(i)|c.needs[i];if(size(ai)>room)continue;
                    if(req==1){consider(ai,t);continue;}
                    for(Mask b=m;b;){
                        int j=pop(b);Mask aj=ai|bit(j)|c.needs[j];if(size(aj)>room)continue;
                        if(req==2){consider(aj,t);continue;}
                        for(Mask d=b;d;){int l=pop(d);consider(aj|bit(l)|c.needs[l],t);}
                    }
                }
            }
        }
    }
    void blind(){
        Mask v=c.bright;
        if(s.held>=0)v&=~bit(s.held);
        while(v){
            int i=pop(v),a=code(g,s,i),k=c.tint[i],open=opens(i);
            int copies=size(c.group[k]&c.bright),support=size(c.group[k]&~c.denied);
            bool pile=bool(c.piles&bit(i)),pair=s.cnt[k]==1;
            int score=7*pair+2*std::min(2,support-1)+std::min(copies,3)+5*open+
                      (profile?12:7)*pile-11*(a<0||a>=64);
            if(s.n==5){
                if(!pair&&std::find(s.cnt,s.cnt+g.kinds,2)==s.cnt+g.kinds)score-=100;
                if(!pile&&!open)score-=10;
            }
            if(backup==Hold||score>quality){backup=a;quality=score;}
            if((s.stock&Life)&&a>=0&&a<64&&(g.main&bit(i))&&s.n==6){
                State r=s;g.advance(r,R+i);
                int val=score;
                for(int t=0;t<g.kinds;t++)if(r.cnt[t]){
                    int f=size(c.group[t]&c.bright&~bit(i))+r.table(t)-s.spare[t];
                    val+=30*(f+r.cnt[t]>=3)+6*(r.cnt[t]==2);
                }
                if(val>revival){revival=val;life=R+i;}
            }
        }
    }
    int choose(){
        make();
        if(best!=Hold)return best;
        blind();
        int pairs=0;
        for(int k=0;k<g.kinds;k++)pairs+=s.cnt[k]==2;
        bool undo=(s.stock&Undo)&&s.last>=0;
        if(s.stock&Move){
            if(s.n>=5||(profile&&s.n==4&&quality<15))return M;
        }else if(s.stock&Mix){
            if(s.n==6){
                if(undo&&((!pairs)||(pairs==1&&s.cnt[s.face[s.last]]!=2&&profile)))return U;
                return S;
            }
            if(s.n==5&&(quality<0||(profile&&pairs!=1)))return S;
        }
        if(s.n==6)return undo?U:life;
        return backup;
    }
};

inline int evaluate(const Graph& g,const State& s,int style){return Follow(g,s,style).choose();}
inline bool ordinary(int a){return a> -25&&a<R;}
// Evaluate the same blind policy under several possible next faces.
// Two fixed sampling strata. Each supplies 32 summary fields.
struct Future {
    const Position& p;
    explicit Future(const Position& root):p(root){}
    void simulate(int action,int scenario,int variant,int horizon,float* z)const{
        Graph g=p.g;State s=p.s;Pool pool(p,scenario,variant);
        int steps=0,cost=0,first=-1,noMore=-1,firstGroup=-1,peak=0,pressure=0;
        int a=action;
        bool stopped=false;
        for(int j=0;j<horizon;j++){
            if(a==Hold){stopped=true;break;}
            if(!ordinary(a)){
                if(first<0)first=s.landed;
                if(j&&noMore<0)noMore=s.landed;
                cost+=a==M?4:a==U?1:a==S?2:3;
            }
            pool.step(g,s,a,scenario&1);
            if(s.landed&&firstGroup<0)firstGroup=j+1;
            steps+=ordinary(a);
            pressure+=s.n>=5;peak=std::max(peak,s.n);
            if(s.landed>=4)break;
            if(j==0){
                z[0]+=s.landed>0;
                z[1]+=s.n>=5;
                z[2]+=size(g.bright(s));
                z[3]+=size(g.bright(s)&~p.open);
            }
            a=evaluate(g,s,(scenario>>1)&1);
        }
        if(first<0)first=s.landed;
        if(noMore<0)noMore=s.landed;
        int pairs=0,matches=0;
        Mask free=g.bright(s);
        for(int t=0;t<g.kinds;t++){
            pairs+=s.cnt[t]==2;
            if(s.cnt[t]&&s.table(t))matches++;
        }
        int k=0;
        for(Mask m=free;m;){
            int i=pop(m);matches+=s.cnt[s.face[i]]>0;
            k+=g.pos[i].pile>0;
        }
        z[4]+=s.landed;z[5]+=first;z[6]+=noMore;z[7]+=cost;
        z[8]+=s.landed>=1;z[9]+=s.landed>=2;z[10]+=s.landed>=3;z[11]+=s.landed>=4;
        z[12]+=noMore>=1;z[13]+=noMore>=2;z[14]+=noMore>=3;z[15]+=noMore>=4;
        z[16]+=bool(s.stock&Move);z[17]+=bool(s.stock&Undo);
        z[18]+=bool(s.stock&Mix);z[19]+=bool(s.stock&Life);
        z[20]+=stopped;z[21]+=steps;z[22]+=peak;z[23]+=pressure;
        z[24]+=s.n;z[25]+=pairs;z[26]+=matches;z[27]+=k;
        z[28]+=size(free);z[29]+=size(s.live);z[30]+=firstGroup<0?horizon+1:firstGroup;
        z[31]+=float(steps)-.28f*pressure+.4f*matches-.6f*s.n-.6f*cost-3.f*stopped;
    }
    void summary(int action,int samples,int horizon,float* z)const{
        std::fill_n(z,WidthSim,0.f);
        for(int i=0;i<samples;i++)for(int v=0;v<2;v++)
            simulate(action,2*i+v+4,v,horizon,z+v*32);
        for(int i=0;i<WidthSim;i++)z[i]/=samples;
    }
};
} // namespace forecast
