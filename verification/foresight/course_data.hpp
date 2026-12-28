// Synthetic judge storage. Never pass a Deck or the hidden part of a Frame
// to the actor. Actions use physical ids here only to check the transition.
#pragma once
#ifdef __CUDACC_RTC__
#define RACE __device__ __forceinline__
#else
#define RACE inline
#endif
namespace course {
constexpr int N=352,Words=11,Types=24,Tray=6;
constexpr int Out=-999,Move=-101,Undo=-102,Wash=-103,Life=1000;
using Byte=unsigned char;
using U32=unsigned;
struct Deck {
    int id,total,steps,left;
    U32 cell[N];
    Byte after[N];
};
struct Frame {
    int id,turn;
    U32 gone[Words],known[Words],lit[Words];
    short n,stock,mixed,last,held,past,kinds,best,base;
    short tray[6],rack[6],rank[4],prob[4],wait;
    Byte cleared[Types];
};
static_assert(sizeof(Frame)==224&&sizeof(Deck)==1776);
RACE int x(U32 a){return a&127u;}
RACE int y(U32 a){return (a>>7)&127u;}
RACE int z(U32 a){return (a>>14)&255u;}
RACE int pile(U32 a){return int((a>>22)&15u)-1;}
RACE int face(U32 a){return int((a>>26)&31u);}
RACE bool has(const U32* a,int j){return (a[j>>5]>>(j&31))&1u;}
RACE void set(U32* a,int j){a[j>>5]|=1u<<(j&31);}
RACE void clear(U32* a,int j){a[j>>5]&=~(1u<<(j&31));}
RACE int norm(int v){return v<0?-v:v;}
RACE int bigger(int a,int b){return a>b?a:b;}
RACE int smaller(int a,int b){return a<b?a:b;}
RACE bool covers(U32 a,U32 b){return z(a)>z(b)&&norm(x(a)-x(b))<8&&norm(y(a)-y(b))<8;}
} // namespace course
