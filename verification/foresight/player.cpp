// Stateless player API. No files, RNG, deck, seed, case ID or judge are exposed.
#include "inputs.hpp"
#include <cstring>
namespace foresight {
constexpr int H=16;
template<int A,int B>void pass(const float* in,const float (&weight)[A][B],
                              const float (&bias)[B],float* out,bool final=false){
    std::memcpy(out,bias,B*sizeof(float));
    for(int i=0;i<A;i++)for(int j=0;j<B;j++)out[j]+=in[i]*weight[i][j];
    for(int j=0;j<B;j++){
        float v=1.f/(1.f+std::exp(-std::clamp(out[j],-32.f,32.f)));
        out[j]=final?v:out[j]*v;
    }
}
struct Net {
    float mean[Width],scale[Width];
    float w1[Width][192],b1[192],w2[192][96],b2[96],w3[96][64],b3[64],w4[64][H],b4[H];
    void predict(const float* x,float* result)const{
        float v[Width],h[192],a[96],b[64];
        for(int j=0;j<Width;j++)v[j]=std::clamp((x[j]-mean[j])/scale[j],-10.f,10.f);
        pass(v,w1,b1,h);pass(h,w2,b2,a);pass(a,w3,b3,b);pass(b,w4,b4,result,true);
    }
};
struct PairedNet {
    float mean[Width],scale[Width];
    float w1[Width][192],b1[192],w2[192][96],b2[96],w3[384][128],b3[128],
          w4[128][64],b4[64],w5[64][H],b5[H];
    void embed(const float* x,float* a)const{
        float v[Width],h[192];
        for(int j=0;j<Width;j++)v[j]=std::clamp((x[j]-mean[j])/scale[j],-10.f,10.f);
        pass(v,w1,b1,h);pass(h,w2,b2,a);
    }
    void predict(const float* x,const float* reference,float* result)const{
        float u[384],a[128],b[64];embed(x,u);
        for(int i=0;i<96;i++){
            u[96+i]=reference[i];
            u[192+i]=u[i]-reference[i];
            u[288+i]=std::abs(u[i]-reference[i]);
        }
        pass(u,w3,b3,a);pass(a,w4,b4,b);pass(b,w5,b5,result,true);
    }
};
static thread_local Net net;
static thread_local PairedNet contrast;
static thread_local bool paired=false;
static thread_local bool ready=false;
constexpr int Stride=40;
void profile(const Position& p,int act,int rank,float* y,const float* ref){
    float x[Width];
    p.features(act,rank,x);
    y[0]=float(act);y[1]=float(rank);
    // Summary of the constrained public continuation, before and after.
    std::copy_n(x+288,16,y+2);
    y[18]=x[309];y[19]=x[350];y[20]=x[315];y[21]=x[328];y[22]=x[329];y[23]=x[355];
    if(paired)contrast.predict(x,ref,y+24);else net.predict(x,y+24);
}
} // namespace foresight
API int attach(const float* w,int count){
    using namespace foresight;
    ready=false;
    if(!w)return 0;
    paired=count==int(sizeof(PairedNet)/sizeof(float));
    if(paired){
        std::memcpy(&contrast,w,sizeof contrast);
        for(float s:contrast.scale)if(!(s>0))return 0;
        ready=true;return 1;
    }
    if(count!=int(sizeof(Net)/sizeof(float)))return 0;
    std::memcpy(&net,w,sizeof net);
    for(float s:net.scale)if(!(s>0))return 0;
    ready=true;return 1;
}
API int inference(const float* x,int n,float* y){
    using namespace foresight;
    if(!ready||paired||!x||!y||n<0||n>32768)return 0;
    for(int i=0;i<n;i++)net.predict(x+i*Width,y+i*H);
    return 1;
}
API int pairs(const float* x,const float* r,int n,float* y){
    using namespace foresight;
    if(!ready||!paired||!x||!r||!y||n<0||n>32768)return 0;
    for(int i=0;i<n;i++){
        float ref[96];contrast.embed(r+i*Width,ref);
        contrast.predict(x+i*Width,ref,y+i*H);
    }
    return 1;
}
API int estimate(const int16_t* data,int len,const int* order,int n,float* output,int rows,
                 int first,int protect,int delay){
    using namespace foresight;
    if(!ready||!data||!output||rows<1||n<0||n>128||!order)return -1;
    try{
        Position p;
        if(!p.load(data,len))return -1;
        // A root with several independent visible continuations rarely needs
        // inference. A delayed clear may still be relevant when the proposed
        // first tap destroys the second continuation.
        if(p.e.depth>=protect&&protect>0&&p.eligible(first)){
            if(!delay||p.s.n>=6||resource(first)||p.s.cnt[p.g.color(p.s,first)]!=2)return 0;
            State q=p.s;p.g.advance(q,first);
            auto post=exits(p.g,q);
            if(post.depth>=2||post.capped)return 0;
        }
        float ref[96]{};
        if(paired){
            if(!p.eligible(first))return 0;
            int r=int(std::find(order,order+n,first)-order);
            float x[Width];p.features(first,r<n?r:-1,x);
            contrast.embed(x,ref);
        }
        int count=0;
        p.each([&](int a){
            if(count>=rows)throw std::logic_error("insufficient output rows");
            int r=int(std::find(order,order+n,a)-order);
            profile(p,a,r<n?r:-1,output+Stride*count++,ref);
        });
        return count;
    }catch(...){return -1;}
}
