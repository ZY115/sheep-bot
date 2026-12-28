// When a third copy is already bright, an ordinary tap may expose a
// DIFFERENT third copy, unlocking a longer sequence. Evaluate this with
// a deeper horizon only when the incumbent's visible continuation is exhausted.
#include "inputs.hpp"
using namespace foresight;

API int longer(const int16_t* data,int len,int first,int horizon,int cap,int* out,int rows){
    if(!data||!out||rows<1||horizon<2||horizon>12||cap<1||cap>500000)return -1;
    try{
        Position p;
        if(!p.load(data,len))return -1;
        if(p.s.n>5||p.s.held>=0||resource(first)||!p.eligible(first))return 0;
        int t=p.g.color(p.s,first);
        if(p.s.cnt[t]!=2||!p.dim[t])return 0;
        State q=p.s;p.g.advance(q,first);
        // If the budget expired, a longer route could still exist after
        // taking the current third card. Do not assert an advantage.
        auto base=exits(p.g,q,horizon-1,cap);
        if(base.capped||base.depth+1>=horizon)return 0;
        int count=0;
        auto emit=[&](int a,const Exit& ex,int hit,int direct,int uncover){
            check(count<rows,"defer output");
            int* y=out+8*count++;
            y[0]=a;y[1]=ex.depth+hit;y[2]=ex.all%8;y[3]=ex.length;
            y[4]=ex.ways;y[5]=ex.capped;y[6]=direct;y[7]=uncover;
        };
        emit(first,base,1,0,0);
        Mask targets=0;
        for(Mask m=p.s.live&~p.open;m;){
            int j=pop(m);if(p.s.face[j]==t)targets|=bit(j);
        }
        // Any extra reachable group requires consuming a different third
        // copy. A new move that touches a blocker of that copy is a candidate.
        for(Mask m=p.open&p.g.main;m;){
            int i=pop(m);
            if(!p.eligible(i)||p.s.cnt[p.s.face[i]]==2||!(p.g.under[i]&targets))continue;
            q=p.s;p.g.advance(q,i);
            auto next=p.g.bright(q);
            auto found=exits(p.g,q,horizon,cap);
            if(found.depth>base.depth+1)emit(i,found,0,size(next&targets),size(next&~p.open));
        }
        return count;
    }catch(...){return -1;}
}
