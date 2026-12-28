// Re-evaluate the public Plan48 ranking, including its post-ranking adjustments.
// This adapter cannot see the training deal or its counterfactual outcomes.
#pragma once
#include "continuation.hpp"
#include "future.hpp"

namespace recovery {
using namespace foresight;
constexpr int Core=224;
constexpr int Shared=96;
constexpr int Descriptor=Core+Shared;

inline float probability(const Order& o,int a){
    auto j=std::find(o.list.begin(),o.list.end(),a);
    return j==o.list.end()||size_t(j-o.list.begin())>=o.prob.size()?0.f:o.prob[j-o.list.begin()];
}
inline int index(const Order& o,int a){
    auto j=std::find(o.list.begin(),o.list.end(),a);
    return j==o.list.end()?-1:int(j-o.list.begin());
}
struct Mentor {
    lane::PolicyInput model;
    void load(){model.load();}
    Order rank(const Seen& s)const{
        Order o;
        if(!tapPossible(s)){o.begin=rescue(s);return o;}
        std::vector<int> ids;
        auto v=makeInput(s,ids);
        lane::Trail history;
        sheep::Plan a;
        sheep::Budget b;b.most=1;b.rollouts=240;b.millis=0;b.threads=1;b.blindMode=true;
        bool chosen=model.flow.choose(v,s.kinds,b,a,model,&history);
        if(!chosen){a.c.clear();model.flow.rank(v,s.kinds,model,a.c);}
        auto add=[&](int i,float prob){
            if((i>=0&&i==s.held)||std::find(o.list.begin(),o.list.end(),i)!=o.list.end())return;
            o.list.push_back(i);o.prob.push_back(prob);
        };
        for(auto& c:a.c)add(ids[c.tile],float(c.prior));
        if(o.list.empty()){
            for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&(s.n<6||s.hit(i)))add(i,0);
            for(int k=0;k<s.kinds;k++)if(s.out[k]&&(s.n<6||s.heldCount(k)==2))add(-1-k,0);
        }
        if(!o.list.empty())o.begin=o.list.front();
        return o;
    }
};

struct Details {
    const Seen& seen;
    const Position& pos;
    const Order& ranking;
    float context[Shared]{};
    Details(const Seen& s,const Position& p,const Order& o):seen(s),pos(p),ranking(o){
        // Compact description of the visible board, inventory, draw estimates
        // and ambiguity of the card policy. No color IDs or deal identifiers.
        std::copy_n(p.root+69,41,context);
        std::copy_n(p.root+117,11,context+41);
        std::copy_n(p.bag,16,context+52);
        describe(p.e,context+68);
        int counts[Types]{},active=0,repeat=0,unknown=0,low=0;
        for(int i=0;i<s.kinds;i++)unknown+=s.cleared[i]==0;
        for(int j=s.past-1;j>=std::max(0,s.past-24);--j){
            int k=s.history[j].k;
            if(k<0||k>=s.kinds){low++;continue;}
            if(!counts[k]++)active++;
            repeat+=s.heldCount(k)>0;
        }
        context[76]=active;context[77]=repeat;context[78]=unknown;context[79]=low;
        context[80]=int(o.list.size());
        for(int i=0;i<int(o.prob.size());i++){
            float u=o.prob[i];
            if(i<4)context[81+i]=u;
            if(u>0)context[85]-=u*std::log(u);
            if(i>0)context[86]=std::max(context[86],u);
        }
        context[87]=context[81]-context[86];
        context[88]=int(p.publicHits);context[89]=s.pairCount();
        context[90]=o.begin==M;context[91]=o.begin==S;context[92]=o.begin==U;
        context[93]=o.begin>=R;context[94]=o.begin>=0&&o.begin<R&&s.hit(o.begin);
        context[95]=o.begin>=0&&o.begin<R&&s.tiles[o.begin].pile>0;
    }
    void features(int a,int worlds,float* f)const{
        float x[Width];int rank=index(ranking,a);
        pos.features(a,rank,x);
        std::fill_n(f,Core,0.f);
        std::copy_n(x+296,120,f);
        std::copy_n(x+272,16,f+120);
        for(int i=0;i<10;i++)f[136+i]=x[128+72+i];
        f[146]=probability(ranking,a);
        f[147]=std::log(.00001f+f[146]);
        f[148]=f[146]-context[81];f[149]=a==ranking.begin;
        int j=a>=R?a-R:a;
        if(a>=R||!resource(a)){
            int k=pos.g.color(pos.s,j);
            int nearest=100,last=100,own=0,close=0;
            for(int i=seen.past-1;i>=0;i--){
                auto t=seen.history[i];
                if(t.k==k){
                    int d=seen.past-i;
                    last=std::min(last,d);own+=d<=24;
                    if(j>=0){
                        int distance=std::max(std::abs(t.x-seen.tiles[j].x),std::abs(t.y-seen.tiles[j].y));
                        nearest=std::min(nearest,distance);close+=distance<12&&d<=30;
                    }
                }
            }
            f[150]=last;f[151]=own;f[152]=nearest;f[153]=close;
            f[154]=pos.light[k];f[155]=pos.dim[k];f[156]=pos.total[k]+pos.g.cleared[k];
            int hits=0;
            for(int i=0;i<int(ranking.prob.size());i++)if(seen.kind(ranking.list[i])==k){
                f[157]+=ranking.prob[i];hits++;
            }
            f[158]=hits;f[159]=seen.heldCount(k)==1&&f[154]==1;
        }
        if(worlds)forecast::Future(pos).summary(a,worlds,12,f+160);
    }
};
} // namespace recovery
