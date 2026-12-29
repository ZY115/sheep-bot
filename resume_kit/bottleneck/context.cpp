// Inference on a set of independent bright roots, using only the public 96-byte encoding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int Params=192+97*64+65*48+209*96+97*48+49*16+17*8;
template<int A,int B,bool relu=true>
inline const float* dense(const float* p,const float* in,float* out) {
    for(int i=0;i<B;++i){
        const float* w=p+A*i;
        float sums[8]={};
        for(int j=0;j<A;j+=8)
            for(int k=0;k<8;k++)sums[k]+=w[j+k]*in[j+k];
        float v=p[A*B+i];
        for(float z:sums)v+=z;
        out[i]=relu?std::max(0.f,v):v;
    }
    return p+(A+1)*B;
}
}

API int context_score(int n, const std::uint8_t* rows,int length,const float* theta,float* scores){
    if(!rows||!theta||!scores||length!=Params||n<1||n>128)return -1;
    float vectors[128][208];
    float sum[48]{}, high[48]{};
    const float* head=nullptr;
    for(int i=0;i<n;i++){
        float x[96];
        for(int j=0;j<96;j++)
            x[j]=(std::log1p(float(rows[96*i+j]))-theta[j])*theta[j+96];
        auto row=vectors[i];
        auto p=dense<96,64>(theta+192,x,row);
        head=dense<64,48>(p,row,row+64);
        for(int j=0;j<48;j++){
            sum[j]+=row[64+j];
            high[j]=std::max(high[j],row[64+j]);
        }
    }
    for(int i=0;i<n;i++){
        auto row=vectors[i];
        for(int j=0;j<48;j++){
            row[112+j]=sum[j]/n;
            row[160+j]=high[j];
        }
        float a[96],b[48],c[16];
        auto p=dense<208,96>(head,row,a);
        p=dense<96,48>(p,a,b);
        p=dense<48,16>(p,b,c);
        p=dense<16,8,false>(p,c,scores+i*8);
        if(p-theta!=Params)return -2;
    }
    return 0;
}
