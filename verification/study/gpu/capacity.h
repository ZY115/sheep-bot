// Simultaneous first-action compatibility. All that is needed to meet the j-th
// deadline is that the union of the first j target closures, plus the proposed
// initial move, contains at most capacity - tray + 3*(j-1) cards.
// A tight deadline restricts the first move to that union. One spare makes
// every initially legal choice compatible with this deadline.
#ifdef __CUDACC__
#define SPC __device__ __forceinline__
#else
#pragma once
#include <bit>
#define SPC inline
#endif
namespace lane {
struct Capacity {
  using Bits=unsigned long long;
  static constexpr int Width=64,Limit=96,Columns=32;
  struct Pack {
    Bits goal,need;
    unsigned initial,repeat;
    SPC bool accepts(unsigned colors)const{return (initial&~colors)||(repeat&colors);}
  };
  struct Allowed {
    Bits free,one,two;
    SPC Allowed next(Bits u,int slack)const{
      return {slack>0?free:slack==0?free&u:0,
              slack>1?one:slack==1?one&u:0,
              slack>2?two:slack==2?two&u:0};
    }
  };
  Bits color[20],closure[Width],legal,out[9];
  Pack records[Limit];
  int num,bright;
  SPC static Bits bit(int i){return 1ull<<i;}
  SPC static int count(Bits x){
#ifdef __CUDACC__
    return __popcll(x);
#else
    return std::popcount(x);
#endif
  }
  SPC static int first(Bits x){
#ifdef __CUDACC__
    return __ffsll(x)-1;
#else
    return std::countr_zero(x);
#endif
  }
  SPC void offer(Bits target,Bits need,int suit,int take,int room,int held,int residual){
    if(count(need)>room+6)return;
    // For the first such group all copies of this type in the prefix that
    // are necessary for the targets must be among the targets themselves.
    unsigned opening=take==3-held&&!(need&color[suit]&~target)?1u<<suit:0u;
    if(bright>=3){
      if(opening&&count(need)<=room)put(0,Allowed{legal,legal,legal}.next(need,room-count(need)));
      return;
    }
    unsigned again=take==3&&residual>=6-held?1u<<suit:0u;
    if(!opening&&!again)return;
#ifdef __CUDACC__
    int i=atomicAdd(&num,1);
#else
    int i=num++;
#endif
    if(i<Limit)records[i]={target,need,opening,again};
  }
  SPC void enumerate(int t,int held,int room){
    Bits set=color[t];
    int available=count(set);
    if(available+held<3||(bright>=3&&3-held>room))return;
    for(Bits a=set;a;a&=a-1){
      Bits x=closure[first(a)],p=a&-a;
      if(held==2)offer(p,x,t,1,room,held,available);
      if(held==2&&(available<4||bright>=3))continue;
      for(Bits b=a&(a-1);b;b&=b-1){
        Bits y=x|closure[first(b)],q=p|(b&-b);
        if(held==1)offer(q,y,t,2,room,held,available);
        if(held&&(available<6-held||bright>=3))continue;
        for(Bits c=b&(b-1);c;c&=c-1)
          offer(q|(c&-c),y|closure[first(c)],t,3,room,held,available);
      }
    }
  }
  // An initial stock of three groups on the tray and original bright
  // cards cannot fall below two groups at the first clear. That clear
  // also leaves at least three free spaces, so finish both directly.
  SPC void extend(){
    for(int k=0;k<9;k+=3)out[k+1]=out[k+2]=out[k];
  }
  SPC void put(int d,const Allowed& a){
#ifdef __CUDACC__
    if(a.free)atomicOr(out+d,a.free);
    if(a.one)atomicOr(out+d+3,a.one);
    if(a.two)atomicOr(out+d+6,a.two);
#else
    out[d]|=a.free;out[d+3]|=a.one;out[d+6]|=a.two;
#endif
  }
  // Different packs may share non-target prerequisites. A target is
  // consumed at most once. A repeated suit must contribute three new cards.
  SPC Allowed open(const Pack& a,int room)const{
    return Allowed{legal,legal,legal}.next(a.need,room-count(a.need));
  }
  SPC void pair(const Pack& a,const Allowed& x,const Pack& b,int room){
    if(!b.accepts(a.initial)||(a.goal&b.goal))return;
    Bits chosen=a.goal|b.goal,need=a.need|b.need;
    Allowed y=x.next(need,room+3-count(need));
    if(!y.free)return;
    put(1,y);
    unsigned colors=a.initial|b.initial|b.repeat;
    Allowed support={0,0,0};
    for(int j=0;j<num;++j){
      const auto& c=records[j];
      if(!c.accepts(colors)||(c.goal&chosen))continue;
      Bits total=need|c.need;
      Allowed z=y.next(total,room+6-count(total));
      support.free|=z.free;support.one|=z.one;support.two|=z.two;
      if(support.free==y.free&&support.one==y.one&&support.two==y.two)break;
    }
    put(2,support);
  }
  // With at least three groups in the original bright inventory, the
  // first clear is the only deadline left. After a nonmatching first pick
  // either three slots remain (any bright group fits), or at most two.
  // Record only the faces with at most two remaining public predecessors.
  SPC static int face(int t,bool lit,int a,int b,int n){
    if(lit)return n?0:t+1;
    if(n<1||n>2)return 0;
    return (t+1)|((a+1)<<5)|((b+1)<<15);
  }
  SPC static int parent(int face){return ((face>>5)&1023)-1;}
  SPC static int other(int face){return ((face>>15)&1023)-1;}
  SPC static int type(int face){return (face&31)-1;}
  SPC static int shortPath(int pick,const int* cards,int size,const Stats& q){
    int t=type(cards[pick]);
    if(q.held[t]==2)return 1;
    if(q.hit)return 2;
    if(q.slot<=1)return 4; // All three capacities already suffice.
    unsigned one=0,two=0,single=0,pair=0;
    for(int k=0;k<K;++k){
      int f=q.free[k]-(k==t),h=q.held[k]+(k==t);
      unsigned b=1u<<k;
      if(f)one|=b;
      if(f>=2)two|=b;
      if(h==1)single|=b;
      if(h==2)pair|=b;
    }
    if(one&pair)return 2;
    bool chain=false;
    for(int u=0;u<size;++u){
      int e=cards[u],a=parent(e),b=other(e);
      if(a<0)continue;
      if(b==pick){b=a;a=pick;}
      unsigned z=1u<<type(e);
      if(a==pick&&b<0){two|=one&z;one|=z;continue;}
      // Only y would still cover this card. Either y is bright already
      // or it becomes bright immediately after removing the first card.
      int y=a==pick?b:b<0?a:-1;
      if(y<0||!cards[y])continue;
      if(parent(cards[y])>=0&&(parent(cards[y])!=pick||other(cards[y])>=0))continue;
      chain|=bool(z&pair)||((z&single)&&type(e)==type(cards[y]));
    }
    return (one&pair)?2:(chain||(two&single))?3:4;
  }
  SPC void qualify(int row,int length,int room){
    Bits choice=bit(row);
    put(0,{length<=room?choice:0,length+1<=room?choice:0,length+2<=room?choice:0});
  }
  SPC void encode(int pick,float* x)const{
    for(int j=0;j<Columns;++j)x[j]=0;
    if(num>Limit||!legal)return;
    const Bits token=bit(pick);
    int lost=0;
    for(int d=0;d<9;++d){
      bool mine=(out[d]&token)!=0;
      x[d]=mine;
      x[9+d]=float(count(out[d]))/count(legal);
      bool missed=out[d]&&!mine;
      x[18+d]=missed;lost+=missed;
    }
    x[27]=1;
    for(int k=0;k<3;++k){
      int b=3*k;
      Bits deepest=out[b+2]?out[b+2]:out[b+1]?out[b+1]:out[b];
      x[28+k]=deepest==token;
    }
    x[31]=lost*(1.f/9.f);
  }
};
} // namespace lane
#undef SPC
