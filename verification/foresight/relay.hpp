// Form a public-state intervention descriptor with a second policy's action
// distribution, survival forecasts and action embeddings. A slate is chosen
// by the training judge. Every statistic here instead uses ALL legal actions.
#pragma once
#include "mentor.hpp"
#include "swift.cpp"

namespace relay {
using namespace recovery;
constexpr int Wide=448;
struct Prior {
    swift::Policy actor;
    void load(const float* v,int n){
        check(n*sizeof(float)==sizeof(actor),"actor size");
        for(int j=0;j<n;j++)check(std::isfinite(v[j]),"actor parameters");
        std::memcpy(&actor,v,sizeof(actor));
        for(float a:actor.as)check(a>0,"actor scale");
        for(float a:actor.cs)check(a>0,"scene scale");
    }
};

struct Expand {
    const Position& p;
    const Order& order;
    Details d;
    int n=0,actions[actor::Actions]{};
    actor::Scalar raw[actor::C+actor::Actions*swift::Inputs];
    float logits[actor::Actions+6]{},prob[actor::Actions]{},latent[actor::Actions][64]{};
    float summary[32]{};
    int best=-1,first=-1;
    int slot(int a)const{
        for(int j=0;j<n;j++)if(actions[j]==a)return j;
        return -1;
    }
    Expand(const Seen& s,const Position& pos,const Order& o,const Prior& net,const int16_t*):
        p(pos),order(o),d(s,p,o){
        n=swift::observe(s,actions,raw);
        check(n>=0&&n<=actor::Actions,"actor projection");
        if(!n)return;
        net.actor.forward(raw,n,logits,latent);
        first=slot(o.begin);
        best=int(std::max_element(logits,logits+n)-logits);
        const float peak=logits[best];
        auto z=summary;
        float total=0;
        for(int j=0;j<n;j++)total+=prob[j]=std::exp(logits[j]-peak);
        z[0]=n;z[1]=peak;z[2]=std::log(total)+peak;
        for(int j=0;j<n;j++){
            int a=actions[j];
            prob[j]/=total;
            float v=prob[j];
            auto t=raw+actor::C+j*swift::Inputs;
            if(v>0)z[3]-=v*std::log(v);
            z[4]+=v*v;z[5]=std::max(z[5],v);
            z[6]+=v*!!resource(a);z[7]+=v*t[7];
            z[8]+=v*t[49];z[9]+=v*t[107];
            z[10]+=v*t[71];z[11]+=v*t[5];
            z[12]+=logits[j]>peak-1.f;z[13]+=logits[j]>peak-2.f;
            if(a>=S&&a<=M)z[14+M-a]=v;
            if(j!=best)z[17]=std::max(z[17],v);
        }
        z[18]=best==first;z[19]=first<0?0.f:prob[first];
        z[20]=first<0?-32.f:std::max(-32.f,logits[first]-peak);
        z[21]=!!resource(actions[best]);z[22]=index(o,actions[best]);z[23]=z[5]-z[17];
        for(int j=0;j<6;j++)z[24+j]=logits[n+j];
        z[30]=1.f/(1.f+std::exp(-logits[n]));z[31]=first>=0;
    }
    void features(int a,int worlds,int paths,float* x)const{
        check(paths==0,"unexpected extra simulations");
        std::copy_n(d.context,Shared,x);
        d.features(a,worlds,x+Shared);
        auto z=x+Descriptor;
        std::copy_n(summary,32,z);
        std::fill_n(z+32,96,0.f);
        int j=slot(a);
        // A natural clear at six can suppress otherwise feasible items in the
        // actor. Preserve that distinction without inventing a probability.
        if(j<0)return;
        auto t=raw+actor::C+j*swift::Inputs;
        z[32]=1;z[33]=logits[j];z[34]=std::max(-32.f,logits[j]-z[1]);
        z[35]=std::max(-32.f,logits[j]-z[2]);z[36]=prob[j];
        z[37]=j==best;z[38]=j==first;z[39]=z[36]-z[19];
        z[40]=first<0?0.f:std::clamp(logits[j]-logits[first],-32.f,32.f);
        z[41]=prob[j]-prob[best];
        z[42]=z[34]>-1;z[43]=z[34]>-2;
        z[44]=probability(order,a);z[45]=z[36]-z[44];
        z[46]=z[36]*z[30];z[47]=z[36]*(1-z[30]);
        int role=!!resource(a);
        for(int k=0;k<n;++k){
            bool superior=logits[k]>logits[j];
            bool similar=!!resource(actions[k])==role;
            z[48]+=superior;z[49]+=superior&&similar;
            z[50]+=prob[k]*superior;z[51]+=prob[k]*similar;
        }
        z[52]=z[36]/std::max(1.e-6f,z[51]);
        z[53]=z[36]*t[43];z[54]=z[36]*t[22];z[55]=z[36]*t[71];
        auto old=raw+actor::C+best*swift::Inputs;
        constexpr int keys[]={5,7,9,11,49,71,88,107};
        for(int i=0;i<8;i++)z[56+i]=int(t[keys[i]])-int(old[keys[i]]);
        std::copy_n(latent[j],64,z+64);
    }
};
} // namespace relay
