// Public summaries for physical rollout labels. The training judge makes
// a fresh projection; the exact same code is used on a new observation.
#pragma once
#include "mentor.hpp"
#include "face_model.hpp"
#include "cloud_path.hpp"

namespace response {
using namespace recovery;
constexpr int Wide=448;
struct Expand {
    const Seen& s;
    const Position& p;
    Details d;
    cloud::Board graph;
    float context[32]{};
    float piles[64][32]{};
    Expand(const Seen& obs,const Position& pos,const Order& o,const draws::Model& net,const int16_t* raw):
        s(obs),p(pos),d(s,p,o){
        check(graph.load(raw),"branch capacity");
        auto state=p.s;
        auto z=context;
        for(int i=0;i<s.n;i++){
            int k=s.bar[i];
            z[i]=p.light[k];z[6+i]=p.dim[k];z[12+i]=s.heldCount(k);
        }
        if(s.stock&Move&&s.n>=3){
            State r=state;p.g.advance(r,M);
            auto x=exits(p.g,r,4,512);
            z[18]=x.depth;z[19]=std::min(12,x.ways);z[20]=x.all%8;
        }
        if(s.last>=0&&(s.stock&Undo)&&p.s.last>=0){
            State r=state;p.g.advance(r,U);
            auto x=exits(p.g,r,4,512);
            z[21]=x.depth;z[22]=std::min(12,x.ways);
            z[23]=s.heldCount(s.lastType());
        }
        if(s.n<=5&&s.kinds+2<=draws::Colors){
            for(int i=0;i<s.count;i++)if(draws::Context::pile(s,i)&&p.eligible(i)){
                draws::Chance h;h.estimate(net,s,p,i);
                auto a=piles[i];
                a[0]=h.natural;a[1]=h.open;a[2]=h.two;a[3]=h.many;a[4]=h.room;
                a[5]=h.match;a[6]=h.hit;a[7]=h.afterM;a[8]=h.pairs;
                a[9]=h.p[s.kind(i)];a[10]=h.p[s.kinds];a[11]=h.p[s.kinds+1];
                for(int k=0;k<s.kinds;k++){
                    float v=h.p[k];
                    a[12]=std::max(a[12],v);a[13]+=v*v;
                    if(v>0)a[14]-=v*std::log(v);
                    int cnt=s.heldCount(k),lit=p.light[k];
                    a[15]+=v*(cnt==2);a[16]+=v*(cnt==1);a[17]+=v*(cnt+lit==2);
                    a[18]+=v*(p.total[k]==2);a[19]+=v*(cnt+lit>=3);
                    a[20]+=v*(p.dim[k]>0);a[21]+=v*!!s.out[k];
                    a[22]+=v*(cnt&&lit==0);a[23]+=v*(p.total[k]+p.g.cleared[k]>=15);
                    a[24]+=v*((3-p.total[k]%3)%3);a[25]+=v*!!p.pile[k];
                }
                a[26]=h.irreversible;a[27]=h.uncovered;a[28]=h.next;
                ++z[24];z[25]=std::max(z[25],h.natural);z[26]=std::max(z[26],h.two);
                z[27]=std::max(z[27],h.many);z[28]=std::max(z[28],h.hit);
                z[29]=std::max(z[29],h.afterM);z[30]+=h.natural;
                z[31]=std::max(z[31],h.match);
            }
        }
    }
    void features(int a,int worlds,int paths,float* x)const{
        std::copy_n(d.context,Shared,x);
        d.features(a,worlds,x+Shared);
        auto y=x+Descriptor;
        std::fill_n(y,64,0.f);
        if(paths>0){
            int sums[64]{};
            for(int j=0;j<paths;j++)for(int mode=0;mode<2;mode++){
                cloud::Trace h;
                cloud::Path route(graph,j,mode);
                check(route.run(a,j&1,h),"public rollout failed");
                for(int k=0;k<32;k++)sums[mode*32+k]+=h.metric(k);
            }
            for(int j=0;j<64;j++)y[j]=float(sums[j])/paths;
        }
        std::copy_n(context,32,y+64);
        if(a>=0&&a<s.count){
            std::copy_n(piles[a],32,y+96);
            y[125]=piles[a][0]-context[25];y[126]=piles[a][2]-context[26];y[127]=piles[a][6]-context[28];
        }else std::fill_n(y+96,32,0.f);
    }
};
} // namespace response
