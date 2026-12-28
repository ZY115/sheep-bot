// A bounded, public-state expectimax tree. No access to a deck or a judge.
#include "frontier.hpp"
#include <limits>
namespace joint {

struct Net {
    float mean[D],scale[D],a[D][64],b[64],c[64][32],d[32],e[32][5],bias[5];
    float value(float* x,float* probs=nullptr)const{
        float h[64],z[32],y[5];
        std::memcpy(h,b,sizeof h);std::memcpy(z,d,sizeof z);std::memcpy(y,bias,sizeof y);
        for(int i=0;i<D;i++){
            float v=(x[i]-mean[i])/scale[i];
            for(int j=0;j<64;j++)h[j]+=v*a[i][j];
        }
        for(int i=0;i<64;i++)if(h[i]>0)for(int j=0;j<32;j++)z[j]+=h[i]*c[i][j];
        for(int i=0;i<32;i++)if(z[i]>0)for(int j=0;j<5;j++)y[j]+=z[i]*e[i][j];
        for(float& v:y)v=1.f/(1.f+std::exp(-std::clamp(v,-24.f,24.f)));
        if(probs)std::memcpy(probs,y,sizeof y);
        return .46f*y[0]+.13f*y[1]+.12f*y[2]+.11f*y[3]+.18f*y[4];
    }
};
struct Dice {
    uint32_t x;
    uint32_t next(){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
    int draw(int n){return int((uint64_t(next())*n)>>32);}
};
struct Edge {
    int act;
    float q=0;
};
constexpr int none=-999;
struct Search {
    Graph g;
    const Net& net;
    int base,visits=0,deep=0,both=0;
    float baseScore=-1,topScore=-1;
    int best=none;
    // Interpolate a residual bag between the minimum required by triples
    // and a near-even allocation. No sampling from the actual deck.
    int bag(const State& s,int* out,bool shuffle)const{
        int seen[K]{},n=0;
        for(Mask m=s.live;m;){int i=pop(m);++seen[int(s.face[i])];}
        for(int t=0;t<g.kinds;t++){
            int external=s.cnt[t]+s.table(t)+g.cleared[t];
            int exposed=seen[t]+external;
            int need=(3-exposed%3)%3;
            out[t]=need+(s.past<194&&exposed+need<15?3:0);
        }
        if(shuffle)for(Mask m=s.live&g.main;m;){int i=pop(m);out[int(s.face[i])]++;}
        for(int t=0;t<g.kinds;t++)n+=out[t];
        return n;
    }
    int sample(int* counts,int& n,Dice& r)const{
        if(!n)return r.draw(g.kinds);
        int k=r.draw(n--),t=0;
        while(k>=counts[t])k-=counts[t++];
        --counts[t];return t;
    }
    float leaf(const State& s){
        ++visits;
        float f[D];g.features(s,f);
        if(f[122]&&!(s.stock&(Move|Mix|Life))&&(!(s.stock&Undo)||s.last<0))return 0;
        float v=net.value(f);
        // On short horizons the evaluator may undervalue freeing a slot:
        // the model has been trained on the older policy's continuations.
        return v+.009f*s.landed;
    }
    // Generate legal pick and resource edges together. A clear is free,
    // hence retain all clear choices but postpone other actions at a hit.
    int actions(const State& s,Edge* e,bool root)const{
        int n=0;
        bool hit=false;
        Mask free=g.bright(s);
        auto add=[&](int i){
            int t=g.color(s,i);
            if(s.cnt[t]==2){
                if(!hit)n=0;
                hit=true;e[n++]={i};
            }else if(!hit&&s.n<6)e[n++]={i};
        };
        for(Mask m=free;m;){int i=pop(m);if(i!=s.held)add(i);}
        for(int t=0;t<g.kinds;t++)if(s.spare[t])add(-1-t);
        for(int i=0;i<3;i++)if(s.cover[i]>=0)add(64+i);
        if(!hit){
            if((s.stock&Move)&&s.n==6)e[n++]={M};
            if((s.stock&Undo)&&s.last>=0&&s.n>=4)e[n++]={U};
            if((s.stock&Mix)&&s.n>=3)e[n++]={S};
            if(!n&&(s.stock&Life)&&s.n==6){
                for(Mask m=free&g.main;m;)e[n++]={R+pop(m)};
            }
        }
        // Never evaluate the proposed line using a different action code.
        if(root&&base!=none){
            bool found=false;for(int j=0;j<n;++j)found|=e[j].act==base;
            if(!found&&base>=-K&&base<64&&base!=s.held&&s.n<6)e[n++]={base};
        }
        return n;
    }

    // Stop this sample at the first new, unmodelled frontier. A virtual
    // card may take part in the next node but never escape as a real tap.
    float edge(const State& p,int act,int depth,int room,uint32_t seed){
        State s=p;
        int pick=act>=R?act-R:act;
        int t=pick>=-K?g.color(p,pick):-1;
        g.advance(s,act);
        bool clear=s.landed!=p.landed;
        if(clear)g.cleared[t]+=3;
        bool board=pick>=0&&pick<64&&(g.main&bit(pick));
        int extra=61+depth;
        bool reveal=board&&extra<64;
        bool pile=reveal&&g.pos[pick].pile>0&&!(g.under[pick]&s.live);
        Mask anchor=0;
        if(reveal&&!pile){
            for(Mask m=g.bright(s)&g.main;m;){
                int j=pop(m);
                if(std::abs(g.pos[j].x-g.pos[pick].x)<=8&&std::abs(g.pos[j].y-g.pos[pick].y)<=8)
                    anchor|=bit(j);
            }
            if(!anchor)reveal=false;
        }
        int samples=1;
        if(act==S)samples=depth==0?24:6;
        else if(reveal)samples=pile?8:3;
        samples=std::min(samples,std::max(1,room));
        int remaining=room-samples;
        float sum=0;
        for(int k=0;k<samples;k++){
            Dice rng{(seed+uint32_t(k+1)*0x9e3779b9u)|1u};rng.next();rng.next();
            State q=s;
            int block=-1;
            bool create=false;
            if(act==S){
                int c[K]{},n=bag(s,c,true);
                for(Mask m=s.live&g.main;m;){int j=pop(m);q.face[j]=sample(c,n,rng);}
            }else if(reveal){
                int links=size(g.under[pick]&s.live);
                int pct=g.pos[pick].y>=52?(links==1?97:28):(links==1?87:64);
                create=pile||rng.draw(100)<pct;
                if(create){
                    int c[K]{},n=bag(s,c,false);
                    if(!n&&p.past>=194)create=false;
                    else{
                        q.face[extra]=sample(c,n,rng);
                        q.live|=bit(extra);g.main|=bit(extra);
                        g.pos[extra]=g.pos[pick];g.pos[extra].pile=std::max(0,g.pos[pick].pile-1);
                        g.link(pick,extra);
                        if(!pile){
                            Mask m=anchor;
                            for(int j=rng.draw(size(m));j>0;--j)pop(m);
                            block=pop(m);g.link(block,extra);
                        }
                    }
                }
            }
            int allocation=remaining>0?remaining/samples:0;
            float first=leaf(q);
            if(allocation>=2&&depth<5){
                float next=node(q,depth+1,allocation,rng.next());
                if(next>=0)first=.18f*first+.82f*next;
            }
            sum+=first;
            if(create){
                g.main&=~bit(extra);g.under[pick]&=~bit(extra);g.above[extra]=0;
                if(block>=0)g.under[block]&=~bit(extra);
            }
        }
        if(clear)g.cleared[t]-=3;
        return sum/samples;
    }

    float node(const State& s,int depth,int budget,uint32_t seed){
        deep=std::max(deep,depth);
        Edge e[96];
        int n=actions(s,e,!depth);
        if(n==0)return s.n==6?0.f:-1.f;
        if(budget<n)return -1;
        int start=visits;
        bool taps=false,items=false;
        for(int i=0;i<n;i++){
            int a=e[i].act;
            taps|=a>=-K&&a<64;
            items|=a<-K||a>=R;
            int cost=a==S?24:8;
            int allowance=std::min(cost,budget-(visits-start)-(n-1-i));
            e[i].q=edge(s,a,depth,allowance,seed);
        }
        if(!depth)both=taps&&items;
        std::stable_sort(e,e+n,[](Edge a,Edge b){return a.q>b.q;});
        int width=std::min(n,depth==0?4:2);
        if(depth==0){
            for(int i=width;i<n;++i)if(e[i].act==base){std::swap(e[i],e[width-1]);break;}
        }
        int extra=(budget-(visits-start))/width;
        if(extra>=6&&depth<5){
            for(int i=0;i<width;i++){
                int a=e[i].act;
                if(a==S&&extra<(depth==0?48:12))continue;
                float future=edge(s,a,depth,extra,seed);
                e[i].q=.24f*e[i].q+.76f*future;
            }
        }
        float v=-1;
        // Use the shortlisted actions after a re-search. Otherwise untouched
        // optimistic leaves beat candidates which paid for deeper inspection.
        for(int i=0;i<width;i++){
            if(depth==0&&e[i].act==base)baseScore=e[i].q;
            if(e[i].q>v){
                v=e[i].q;
                if(depth==0){best=e[i].act;topScore=v;}
            }
        }
        return v;
    }
};
} // namespace joint

API int choose(const int16_t* data,int length,const float* weights,int nw,int base,
               int budget,uint32_t seed,float* result){
    using namespace joint;
    if(nw*int(sizeof(float))!=sizeof(Net)||budget<1||budget>100000)return none;
    Net net;
    std::memcpy(&net,weights,sizeof net);
    Search engine{Graph{},net,base};
    State s;
    if(!engine.g.load(data,length,s))return none;
    engine.node(s,0,budget,seed);
    result[0]=engine.baseScore;result[1]=engine.topScore;
    result[2]=engine.visits;result[3]=engine.both;result[4]=engine.deep;
    return engine.best;
}

API int predict(const int16_t* data,int length,const float* weights,int nw,float* result){
    using namespace joint;
    Graph graph;
    State s;
    if(nw*int(sizeof(float))!=sizeof(Net)||!graph.load(data,length,s))return 0;
    Net net;
    std::memcpy(&net,weights,sizeof net);
    float f[D];
    graph.features(s,f);net.value(f,result);
    return 1;
}
