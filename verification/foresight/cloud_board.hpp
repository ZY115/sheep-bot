// Shared integer input for NVRTC and the Windows reference.
// Only public packets and an eligible first action are inputs.
#pragma once
#ifdef __CUDACC_RTC__
#define CB __device__ __forceinline__
#else
#include <bit>
#define CB inline
#endif
namespace cloud {
using Word=unsigned long long;
using Code=signed char;
constexpr int Batch=416,K=24,Size=64,Depth=16;
constexpr int M=-101,U=-102,S=-103,R=1000,Stop=-999;
CB int lo(int i,int j){return i<j?i:j;}
CB int hi(int i,int j){return i>j?i:j;}
CB int ab(int i){return i<0?-i:i;}
CB Word bit(int i){return Word(1)<<i;}
CB int remove(Word& x){
#ifdef __CUDACC_RTC__
    int i=__ffsll(x)-1;
#else
    int i=std::countr_zero(x);
#endif
    x&=x-1;return i;
}
CB int size(Word x){
#ifdef __CUDACC_RTC__
    return __popcll(x);
#else
    return std::popcount(x);
#endif
}
struct Random {
    unsigned x;
    CB unsigned next(){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
    CB int limit(int n){return int((Word(next())*unsigned(n))>>32);}
};
struct Board {
    int k,n,count,stock,held,last,total;
    Word live,main,never,single,up[64],down[64];
    Code color[64],pile[64],on[24],tray[7];
    CB bool load(const short* p){
        count=p[0];k=p[1];n=p[3];stock=p[4];held=p[6];last=-1;
        if(count<0||count>56||k<1||k>K||n<0||n>6)return false;
        int len=10+n+2*k+count*6;
        if(len>Batch)return false;
        main=never=single=0;live=bit(count)-1;total=0;
        int w=10;
        for(int i=0;i<n;i++)tray[i]=Code(p[w++]);
        for(int i=0;i<k;i++)on[i]=Code(p[w++]);
        for(int i=0;i<n;i++)on[int(tray[i])]++;
        for(int i=0;i<64;i++)up[i]=down[i]=0;
        int num=count;
        for(int i=0;i<k;i++){
            int t=p[w++];
            if(t<0||t>3||num+t>59)return false;
            for(int j=0;j<t;j++){
                color[num]=i;pile[num]=-1;single|=bit(num);live|=bit(num);++num;++on[i];
            }
        }
        const short* cells=p+w;
        for(int i=0;i<count;i++){
            auto a=cells+6*i;
            if(a[3]<0||a[3]>=k)return false;
            color[i]=Code(a[3]);on[a[3]]++;pile[i]=Code(a[4]);
            if(a[0]<1000)main|=bit(i);
            if(a[5])continue;
            for(int j=0;j<count;j++){
                auto b=cells+6*j;
                if(b[2]>a[2]&&ab(b[0]-a[0])<8&&ab(b[1]-a[1])<8){
                    up[i]|=bit(j);down[j]|=bit(i);
                }
            }
            if(!up[i])never|=bit(i);
        }
        if(p[7]>=0&&p[7]<k&&p[8]<1000){
            for(int i=0;i<n;i++)if(tray[i]==p[7])last=num;
            if(last>=0){
                main|=bit(num);color[num]=Code(p[7]);pile[num]=0;
                for(int j=0;j<count;j++){
                    auto a=cells+6*j;
                    if(ab(p[8]-a[0])<8&&ab(p[9]-a[1])<8){
                        up[j]|=bit(num);down[num]|=bit(j);
                    }
                }
                ++num;
            }
        }
        for(int i=0;i<k;i++)total+=on[i];
        count=num;
        // A fresh move-out can add three singles. Revival may add a second row.
        return num+3*!!(stock&1)+3*!!(stock&8)<=64;
    }
};
} // namespace cloud
