// One conditional path. Only draw() and shuffled() see a hypothetical bag.
// The follower has no API for seeing future draws or probing alternatives.
#pragma once
#ifndef __CUDACC_RTC__
#include "cloud_board.hpp"
#endif

namespace cloud {
struct Exposed {
    const Board& g;
    Word real,extra,upper,rest;
    Code face[64],piles[64],tray[7],buried[3];
    Word counts;
    int n,next,flags,last,held,stack,hit;
    CB int heldCount(int t)const{return int((counts>>(2*t))&3);}
    CB bool push(int t){
        if(heldCount(t)==2){
            int k=0;
            for(int j=0;j<n;j++)if(tray[j]!=t)tray[k++]=tray[j];
            counts-=Word(2)<<(2*t);++hit;n=k;return true;
        }
        int at=n;
        if(heldCount(t))for(int i=0;i<n;i++)if(tray[i]==t)at=i+1;
        for(int j=n;j>at;j--)tray[j]=tray[j-1];
        ++n;tray[at]=Code(t);counts+=bit(t*2);
        return false;
    }
    CB explicit Exposed(const Board& b):g(b),real(b.live),extra(0),upper(0),rest(b.single),
        counts(0),n(b.n),next(b.count),flags(b.stock),last(b.last),held(b.held),stack(-1),hit(0){
        for(int j=0;j<3;j++)buried[j]=-1;
        for(int j=0;j<n;j++){
            tray[j]=b.tray[j];
            counts+=bit(2*tray[j]);
        }
        for(int j=0;j<b.count;j++){face[j]=b.color[j];piles[j]=b.pile[j];}
    }
    CB Word bright()const{
        Word active=extra;
        for(Word r=real&~g.never;r;){
            int j=remove(r);if(!(g.up[j]&real))active|=bit(j);
        }
        if(held>=0)active&=~bit(held);
        return active;
    }
    CB bool strip(bool revive,Random& slots){
        if(n<3||next>61||!(flags&(revive?8:1)))return false;
        if(revive){
            stack=next;
            int order[3]={0,1,2};
            int j=slots.limit(3),x=order[j];order[j]=2;order[2]=x;
            j=slots.limit(2);x=order[j];order[j]=1;order[1]=x;
            int i=0;
            for(Word r=rest;r;){
                int t=remove(r);
                if(i>=3)return false;
                buried[order[i++]]=Code(t);real&=~bit(t);
            }
            rest=0;
        }
        for(int i=0;i<3;i++){
            face[next]=tray[i];piles[next]=-1;
            counts-=bit(2*tray[i]);real|=bit(next);
            if(revive)upper|=bit(next);
            else rest|=bit(next);
            ++next;
        }
        n-=3;for(int j=0;j<n;j++)tray[j]=tray[j+3];
        held=last=-1;flags&=~(revive?8:1);
        return true;
    }
    // Compare known clears, one-step releases and explicit rescues. Never
    // inspect a hypothetical draw while ranking cards that are still covered.
    CB int choose(int style)const{
        Word a=bright();
        unsigned one=0,two=0,three=0;
        for(Word r=a;r;){
            int i=remove(r);
            unsigned u=1u<<face[i];three|=two&u;two|=one&u;one|=u;
        }
        int top=-99999,best=Stop;
        for(Word r=a;r;){
            int i=remove(r),t=face[i],m=heldCount(t);
            if(n==6&&m<2)continue;
            int trip=m==2?3:(m==1&&(two>>t&1))?2:(!m&&(three>>t&1))?1:0;
            int opens=0,leads=0;
            if(real&bit(i)){
                for(Word d=g.down[i]&real&~g.never;d;){
                    int j=remove(d);
                    if((g.up[j]&real)!=bit(i))continue;
                    ++opens;
                    int q=face[j],help=heldCount(q)+(q==t);
                    leads=hi(leads,help>=2?2:(help>0&&(one>>q&1))?1:0);
                }
            }
            bool pile=piles[i]>0;
            int score=1000*trip+150*leads+19*hi(m,0)+15*lo(opens,3)+
                      int(pile)*(style?27:16)-12*int(!(bit(i)&g.main))+
                      5*int(two>>t&1)-5*int(rest>>i&1);
            if(!trip&&m==0&&n==5&&!(counts&0xaaaaaaaaaaaaaaaaull))score-=90;
            if(score>top){top=score;best=i;}
        }
        if(top>=1000)return best;
        if(n==6||best==Stop){
            if((flags&1)&&n>=3)return M;
            if((flags&4)&&(style||!(flags&2)||last<0))return S;
            if((flags&2)&&last>=0)return U;
            if(flags&4)return S;
            if((flags&8)&&n==6){
                Word r=a&g.main;
                int bestLife=Stop,maxScore=-10000;
                while(r){
                    int i=remove(r),t=face[i];
                    int val=4*heldCount(t)+2*(piles[i]>0)+((two>>t)&1);
                    if(val>maxScore)maxScore=val,bestLife=R+i;
                }
                return bestLife;
            }
            return Stop;
        }
        if(n==5&&top<260){
            if(flags&1)return M;
            if((flags&4)&&(style||top<0))return S;
            if(top<0&&(flags&2)&&last>=0)return U;
        }
        if(n==4&&(flags&4)&&!(flags&1)&&style&&top<20)return S;
        return best;
    }
};

struct Bag {
    Code amount[K];
    Random tile,mix,show,slots;
    int remaining;
    CB Bag(const Board& b,int world,int regime):
        tile{0x9be4a935u+unsigned(world)*915161u},mix{0x974aae3bu+unsigned(world)*922947u},
        show{0x4b936a13u+unsigned(world)*84367u},slots{0x94714f81u+unsigned(world)*461981u},remaining(0){
        int goal=regime?18:15;
        for(int i=0;i<b.k;i++){
            int min=(3-b.on[i]%3)%3;
            int v=hi(min,goal-b.on[i]);
            amount[i]=Code(v);remaining+=v;
        }
    }
    CB int take(Random& rng,int k){
        if(!remaining)return -1;
        int r=rng.limit(remaining);
        for(int i=0;i<k;i++){
            if(r<amount[i]){--amount[i];--remaining;return i;}
            r-=amount[i];
        }
        return -2;
    }
    CB void add(int t){++amount[t];++remaining;}
};

struct Trace {
    int turns,initial,first,third,end,flags,hits,before,spent,probe,reveals,plain,stockFirst,spentAt;
    int after2,after5,after9,spare,pairs,ready,barmin,stop,atRisk,singletons;
    CB int metric(int i)const{
        switch(i){
        case 0:return turns;case 1:return hits;case 2:return end;case 3:return flags;
        case 4:return hits>0;case 5:return hits>=2;case 6:return hits>=4;case 7:return stop;
        case 8:return after2;case 9:return after5;case 10:return after9;
        case 11:return before;case 12:return spent;case 13:return probe;case 14:return reveals;case 15:return plain;
        case 16:return first;case 17:return third;case 18:return spentAt;case 19:return initial;
        case 20:return stop&&hits<2;case 21:return stockFirst;case 22:return spare;case 23:return pairs;
        case 24:return (flags&1)!=0;case 25:return (flags&2)!=0;case 26:return (flags&4)!=0;
        case 27:return (flags&8)!=0;case 28:return barmin;case 29:return atRisk;
        case 30:return singletons;default:return ready;
        }
    }
};

struct Path {
    Exposed d;
    Bag b;
    bool latestVirtual;
    int old,thickness,cached,behind,depth;
    CB Path(const Board& g,int j,int mode):d(g),b(g,j,mode),latestVirtual(false),
        old(g.last<0?-1:g.color[g.last]),thickness(0),cached(-1),behind(-1),depth(0){}
    CB bool back(){
        if(!(d.flags&2)||d.last<0||old<0||!d.heldCount(old))return false;
        int at=d.n-1;
        while(at>=0&&d.tray[at]!=old)--at;
        if(at<0)return false;
        d.counts-=bit(2*old);--d.n;
        for(int j=at;j<d.n;j++)d.tray[j]=d.tray[j+1];
        int i=d.last;
        // If the trial really showed a new face, undo hides that same face.
        // It reappears on retaking the returned top unless a shuffle intervenes.
        if(d.extra&bit(i)){
            cached=i;behind=d.face[i];depth=d.piles[i];
            d.extra&=~bit(i);
        }
        d.face[i]=Code(old);d.piles[i]=Code(thickness);
        if(latestVirtual)d.extra|=bit(i);else d.real|=bit(i);
        d.held=i;d.last=-1;d.flags&=~2;return true;
    }
    CB bool shuffled(){
        if(!(d.flags&4))return false;
        Word main=(d.real|d.extra)&d.g.main;
        for(Word r=main;r;){int i=remove(r);b.add(d.face[i]);}
        if(cached>=0)b.add(behind);
        for(Word r=main;r;){
            int i=remove(r),next=b.take(b.mix,d.g.k);
            if(next<0)return false;
            d.face[i]=Code(next);
        }
        if(cached>=0)behind=b.take(b.mix,d.g.k);
        d.flags&=~4;d.held=-1;
        return true;
    }
    CB bool tap(int a,int style,Trace& f){
        bool revive=a>=R;
        if(revive)a-=R;
        if(a<0){
            int tile=-1;
            for(Word r=d.rest;r;){
                int i=remove(r);
                if(d.face[i]==-1-a){tile=i;break;}
            }
            a=tile;
        }
        if(a<0||a>=64||a==d.held||!((d.real|d.extra)&bit(a)))return false;
        if((d.real&bit(a))&&((d.g.up[a]&d.real)||(d.g.never&bit(a))))return false;
        bool main=d.g.main&bit(a);
        int t=d.face[a];
        if(t<0||t>=d.g.k||(!revive&&d.n==6&&d.heldCount(t)<2))return false;
        if(revive&&(!main||d.n!=6||d.heldCount(t)==2||!(d.flags&8)))return false;
        latestVirtual=bool(d.extra&bit(a));
        d.extra&=~bit(a);d.real&=~bit(a);d.rest&=~bit(a);d.held=-1;
        d.last=main?a:-1;old=t;thickness=d.piles[a];
        if(d.push(t))d.last=-1;
        if(main){
            ++f.plain;
            if(thickness>0)++f.probe;
            int draw=-1,next=0;
            if(cached==a){
                draw=behind;next=depth;cached=-1;
            }else if(thickness>0||(thickness==0&&!(d.g.down[a]&d.real)&&b.show.limit(1000)<(style?33:8))){
                draw=b.take(b.tile,d.g.k);next=hi(-1,thickness-1);
            }
            if(draw>=0){
                ++f.reveals;
                d.face[a]=Code(draw);d.piles[a]=Code(next);d.extra|=bit(a);
            }
        }else if(d.upper&bit(a)){
            int j=a-d.stack;
            if(j<0||j>=3)return false;
            if(d.buried[j]>=0)d.real|=bit(d.buried[j]);
            d.upper&=~bit(a);
        }
        return !revive||d.strip(true,b.slots);
    }
    CB bool run(int action,int style,Trace& f){
        f={};f.first=f.third=f.spentAt=Depth+1;f.barmin=6;
        for(int j=0;j<Depth;j++){
            if(j)action=d.choose(style);
            if(action==Stop){f.stop=1;break;}
            bool ok;
            int oldStock=d.flags;
            if(action==M)ok=d.strip(false,b.slots);
            else if(action==U)ok=back();
            else if(action==S)ok=shuffled();
            else ok=tap(action,style,f);
            if(!ok||d.n>6||d.n<0||(d.real&d.extra))return false;
            if(d.flags!=oldStock)++f.spent;
            if(j&&oldStock!=d.flags&&f.spentAt==Depth+1){
                f.spentAt=j;f.before=d.hit;
            }
            ++f.turns;
            if(d.hit>0&&f.first>j+1)f.first=j+1,f.stockFirst=d.flags;
            if(d.hit>=3&&f.third>j+1)f.third=j+1;
            if(j==0)f.initial=d.n;
            if(j<2)f.after2=d.hit;
            if(j<5)f.after5=d.hit;
            if(j<9)f.after9=d.hit;
            f.barmin=lo(d.n,f.barmin);
            f.atRisk+=d.n>=5;
            f.singletons+=d.n==6&&!(d.counts&0xaaaaaaaaaaaaaaaaull);
            if(d.hit>=5)break;
        }
        f.flags=d.flags;f.hits=d.hit;f.end=d.n;f.spare=size(d.rest|d.upper);
        f.pairs=size(d.counts&0xaaaaaaaaaaaaaaaaull);
        for(Word r=d.bright();r;){
            int i=remove(r);
            f.ready+=d.heldCount(d.face[i])==2;
        }
        if(f.spentAt==Depth+1)f.before=d.hit;
        if(!f.stop&&f.turns==Depth&&d.choose(style)==Stop)f.stop=1;
        return true;
    }
};
} // namespace cloud
