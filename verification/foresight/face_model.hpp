// Posterior over ordinary public types, unseen type, no unique new face.
// The input and output axes move with a relabelling of the observation.
#pragma once
#include "surface.hpp"
#include "inputs.hpp"

namespace draws {
template<int I,int O>
struct Layer {
    float w[I][O]{},bias[O]{};
    void apply(const float* in,float* out)const{
        std::copy_n(bias,O,out);
        for(int j=0;j<I;j++)for(int t=0;t<O;t++)out[t]+=in[j]*w[j][t];
        if constexpr(O!=1)for(int j=0;j<O;j++)out[j]/=1+std::exp(std::clamp(-out[j],-60.f,60.f));
    }
};
struct Model {
    float mu[Channels]{},scale[Channels]{};
    Layer<Channels,96> a;
    Layer<96,48> b;
    Layer<144,96> c;
    Layer<96,48> d;
    Layer<48,1> e;
    void load(const float* src,int n){
        check(n*sizeof(float)==sizeof(Model),"weights shape");
        for(int i=0;i<n;i++)check(std::isfinite(src[i]),"invalid parameter");
        std::memcpy(this,src,sizeof(Model));
        for(auto r:scale)check(r>0,"invalid scaling");
    }
    void predict(const Context& h,float* p)const{
        int kinds=h.x[0][6],n=0;
        check(kinds>0&&kinds+2<=Colors,"face size");
        float mean[48]{},mx[48],v[Colors][144],tmp[96];
        bool valid[Colors]{};
        std::fill_n(mx,48,-10000.f);
        std::fill_n(p,Colors,0.f);
        for(int k=0;k<kinds+2;k++){
            if(!h.x[k][26]&&k<kinds)continue;
            valid[k]=true;++n;
            float r[Channels];
            for(int j=0;j<Channels;j++)
                r[j]=std::clamp((float(h.x[k][j])-mu[j])/scale[j],-12.f,12.f);
            a.apply(r,tmp);b.apply(tmp,v[k]);
            for(int i=0;i<48;i++){
                mean[i]+=v[k][i];mx[i]=std::max(mx[i],v[k][i]);
            }
        }
        check(n>=2,"face pooling");
        for(float& x:mean)x/=n;
        float peak=-1e30f,sum=0.f;
        for(int k=0;k<kinds+2;k++)if(valid[k]){
            std::copy_n(mean,48,v[k]+48);std::copy_n(mx,48,v[k]+96);
            float r[48];c.apply(v[k],tmp);d.apply(tmp,r);e.apply(r,p+k);
            peak=std::max(peak,p[k]);
        }
        for(int k=0;k<kinds+2;k++)if(valid[k])sum+=p[k]=std::exp(p[k]-peak);
        check(sum>0&&std::isfinite(sum),"face probabilities");
        for(int k=0;k<kinds+2;k++)p[k]/=sum;
    }
};

struct Chance {
    float p[Colors]{},natural=0,open=0,two=0,many=0,room=0,match=0,hit=0,afterM=0;
    int pairs=0,next=0,uncovered=0;
    bool irreversible=false;
    void estimate(const Model& net,const Seen& s,const Position& q,int a){
        check(q.eligible(a)&&Context::pile(s,a),"impossible tap");
        Context f;f.build(s,a);net.predict(f,p);
        State r=q.s;q.g.advance(r,a);
        for(int k=0;k<s.kinds;k++)pairs+=r.cnt[k]==2;
        irreversible=r.n==6&&!pairs;
        uncovered=size(q.g.bright(r)&~q.open);
        next=r.n;
        for(int k=0;k<s.kinds+2;k++)if(p[k]>0){
            State x=r;
            // Treat the one newly playable card as a free single. This is for
            // natural groups only; no assertion is made about the card under it.
            if(k<s.kinds){
                ++x.spare[k];
                hit+=p[k]*(x.cnt[k]==2);
                match+=p[k]*(x.cnt[k]!=0);
            }
            Exit w=exits(q.g,x,3,384);
            int depth=w.depth+x.landed;
            natural+=p[k]*(depth>0);
            open+=p[k]*(w.visible>0||x.landed>0);
            two+=p[k]*(depth>=2);many+=p[k]*(depth>=3);
            room+=p[k]*(w.all%8);
            if((x.stock&Move)&&x.n>=3){
                q.g.advance(x,M);
                afterM+=p[k]*(exits(q.g,x,2,192).depth>=2);
            }
        }
    }
};
} // namespace draws
