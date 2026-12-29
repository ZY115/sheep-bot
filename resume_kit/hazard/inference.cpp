// Public observations only. Logits are exposed for independent numerical checks.
#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int D=128,E=96,Z=48,H=32,Limit=128;
constexpr int Stride=(D+1)*E+(E+1)*Z+(2*Z+1)*H+(H+1)+(Z+1)*H+2*Z*H+(H+1);

template<int In> inline float dot(const float*x,const float*y){
    static_assert(In%8==0);
    float a[8]{};
    for(int i=0;i<In;i+=8)for(int j=0;j<8;j++)a[j]+=x[i+j]*y[i+j];
    return (a[0]+a[1]+a[2]+a[3])+(a[4]+a[5]+a[6]+a[7]);
}

template<int In,int Out,bool Bias=true,bool Relu=true>
inline void dense(const float* w,const float* x,float* out){
    for(int j=0;j<Out;j++){
        float a=dot<In>(w+j*In,x)+(Bias?w[In*Out+j]:0.f);
        out[j]=Relu?std::max(a,0.f):a;
    }
}

void forward(int n,const float* x,const float* weights,int models,float* out){
    float input[Limit][D],z[Limit][Z];
    for(int i=0;i<n;i++)for(int j=0;j<D;j++)
        input[i][j]=std::clamp((x[i*D+j]-weights[j])*weights[D+j],-6.f,6.f);
    for(int m=0;m<models;m++){
        auto start=weights+2*D+m*Stride;
        auto b=start+(D+1)*E;
        auto c=b+(E+1)*Z;
        auto d=c+(2*Z+1)*H;
        auto e=d+(H+1);
        auto f=e+(Z+1)*H;
        auto g=f+2*Z*H;
        float set[2*Z]{},buf[E],hidden[H],joint[H];
        for(int i=0;i<n;i++){
            dense<D,E>(start,input[i],buf);
            dense<E,Z>(b,buf,z[i]);
            for(int j=0;j<Z;j++){
                set[j]+=z[i][j];
                set[Z+j]=std::max(set[Z+j],z[i][j]);
            }
        }
        for(int j=0;j<Z;j++)set[j]/=n;
        dense<2*Z,H>(c,set,hidden);
        float critical=dot<H>(d,hidden)+d[H];
        dense<2*Z,H,false,false>(f,set,joint);
        for(int i=0;i<n;i++){
            dense<Z,H,true,false>(e,z[i],hidden);
            for(int j=0;j<H;j++)hidden[j]=std::max(0.f,hidden[j]+joint[j]);
            int off=2*(models*i+m);
            out[off]=critical;
            out[off+1]=dot<H>(g,hidden)+g[H];
        }
    }
}
}

EXPORT int estimate_peak(int groups,int total,const int* sizes,const float* x,
                     int models,int count,const float* weights,float* out){
    if(groups<1||groups>100000||total<1||total>2000000||models<1||models>8||
       !sizes||!x||!weights||!out||count!=2*D+models*Stride)return -1;
    int offset=0;
    for(int j=0;j<groups;j++){
        int n=sizes[j];
        if(n<1||n>Limit||offset+n>total)return -2;
        forward(n,x+offset*D,weights,models,out+offset*(2*models));
        offset+=n;
    }
    return offset==total?0:-3;
}
