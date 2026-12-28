// Float32 reference deployment for the CUDA rollout policy.
// Interface receives a public observation and its history, never a physical ID.
#include "unpack.hpp"
#include "observation.hpp"
#ifdef PROSPECT
#include "prospect.hpp"
#endif
#include <memory>

namespace swift {
using namespace actor;
using foresight::Seen;
#ifdef PROSPECT
constexpr int Inputs=prospect::Width;
#else
constexpr int Inputs=actor::F;
#endif

inline bool project(const Seen& s,Visible& q,int* action){
    if(s.held>=s.count||s.held< -1||s.stock<0||s.stock>15)return false;
    q.kinds=s.kinds;q.n=s.n;q.past=s.past;q.stock=s.stock;q.mixed=s.mixed;
    q.last=s.lastType();
    if(s.last>=0){
        if(q.last<0||q.last>=q.kinds)return false;
        q.lx=s.history[s.last].x;q.ly=s.history[s.last].y;
    }
    for(int j=0;j<s.n;j++){
        if(s.bar[j]<0||s.bar[j]>=q.kinds)return false;
        q.tray[j]=s.bar[j];
    }
    q.count=s.count;
    for(int j=0;j<s.count;j++){
        auto a=s.tiles[j];
        if(a.k<0||a.k>=q.kinds||(a.lit!=0&&a.lit!=1))return false;
        q.u[j]={a.x,a.y,a.k,a.lit||a.x>=1000?a.pile:0,a.lit,a.x>=1000,s.held==j,0,0,0,0,-1};
        action[j]=j;
    }
    for(int k=0;k<q.kinds;k++){
        q.cleared[k]=s.cleared[k];
        if(s.out[k]<0||s.out[k]>3||s.cleared[k]<0||s.cleared[k]%3)return false;
        for(int h=0;h<s.out[k];h++){
            if(q.count>=s.count+3)return false;
            action[q.count]=-1-k;
            q.u[q.count]={1200+q.count*16,0,k,-1,1,1,0,0,0,0,0,-1};
            ++q.count;
        }
    }
    for(int i=0;i<q.count;i++){
        auto& a=q.u[i];
        if(!a.side){
            if(a.open){
                for(int j=0;j<s.past;j++){
                    int x=gap(a.x,s.history[j].x),y=gap(a.y,s.history[j].y);
                    a.played+=x<8&&y<8;
                    a.nearby+=x<13&&y<13;
                }
            }else{
                for(int j=0;j<s.count;j++)if(!q.u[j].open&&s.tiles[j].z>s.tiles[i].z&&a.overlaps(q.u[j])){
                    a.hiddenAbove=1;break;
                }
            }
        }
        q.project(i);
    }
    for(int k=0;k<K;k++)q.suit(k);
    q.summary();
    return true;
}

template<int I,int O>struct Linear{
    float w[I][O],b[O];
    void operator()(const float* x,float* y,const float* r=nullptr,bool swish=true)const{
        for(int j=0;j<O;j++)y[j]=b[j]+(r?r[j]:0.f);
        for(int i=0;i<I;i++)for(int j=0;j<O;j++)y[j]+=x[i]*w[i][j];
        if(swish)for(int j=0;j<O;j++)y[j]/=1.f+std::exp(-std::clamp(y[j],-40.f,40.f));
    }
};
template<int N>void norm(const Scalar* x,const float (&m)[N],const float (&s)[N],float* y){
    for(int j=0;j<N;j++)y[j]=std::clamp((float(x[j])-m[j])*s[j],-10.f,10.f);
}
struct Policy{
    float cm[C],cs[C],am[Inputs],as[Inputs];
    Linear<Inputs,128> local;
    Linear<C,96> context;
    Linear<96,128> scene;
    Linear<128,64> mid;
    Linear<64,96> merge;
    Linear<128,96> pool;
    Linear<96,48> end;
    Linear<48,1> score;
    Linear<128,96> critic;
    Linear<96,48> body;
    Linear<48,6> value;
    void forward(const Scalar* raw,int size,float* scores,float (*latent)[64]=nullptr)const{
        float c[C],x[Inputs],h[128],t[96],f[128],y[Actions][64],z[128]{},mu[96],a[48];
        norm(raw,cm,cs,c);context(c,t);scene(t,f,nullptr,false);
        std::fill(z+64,z+128,-10000.f);
        for(int i=0;i<size;i++){
            norm(raw+C+i*Inputs,am,as,x);local(x,h,f);mid(h,y[i]);
            if(latent)std::copy_n(y[i],64,latent[i]);
            for(int j=0;j<64;j++){
                z[j]+=y[i][j];
                z[64+j]=std::max(z[64+j],y[i][j]);
            }
        }
        for(int j=0;j<64;j++)z[j]/=size;
        pool(z,mu,nullptr,false);
        for(int i=0;i<size;i++){
            merge(y[i],t,mu);end(t,a);score(a,scores+i,nullptr,false);
        }
        critic(z,t);body(t,a);value(a,scores+size,nullptr,false);
    }
};
static thread_local std::unique_ptr<Policy> policy;
int observe(const Seen& s,int* codes,Scalar* raw){
    Visible q{};
    int acts[Capacity];
    if(!project(s,q,acts))return -1;
    q.context(raw);
    int n=0;
    auto emit=[&](int a,int code){
        if(n>=Actions)return false;
#ifdef PROSPECT
        prospect::describe(q,a,raw+C+n*Inputs);
#else
        q.describe(a,raw+C+n*Inputs);
#endif
        codes[n++]=code;
        return true;
    };
    for(int a=S;a<=M;a++)if(q.can(a)&&!emit(a,a))return -1;
    for(int j=0;j<q.count;j++){
        int a=q.option(j);
        if(a!=Stop&&!emit(a,(a>=R?R:0)+acts[j]))return -1;
    }
    return n;
}
} // namespace swift

API int start_policy(const float* w,int n){
    if(!w||n!=int(sizeof(swift::Policy)/sizeof(float)))return 0;
    swift::policy=std::make_unique<swift::Policy>();
    std::memcpy(swift::policy.get(),w,sizeof(swift::Policy));
    return 1;
}

API int actor_input(const int16_t* data,int len,const int16_t* past,int count,int last,
                    int* codes,actor::Scalar* raw,float* scores){
    foresight::Seen s;
    if(!data||!codes||!raw||!scores||!swift::policy||
       !foresight::unpack(data,len,past,count,last,s,actor::Capacity-6))return -1;
    int n=swift::observe(s,codes,raw);
    if(n>0)swift::policy->forward(raw,n,scores);
    return n;
}
