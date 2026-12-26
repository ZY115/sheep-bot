// NVRTC translation unit. One CTA per game. features.h is prepended by cuda.py.
using namespace lane;
struct Tile {
  int kind,h,load,nabove,nbelow,above[6],below[6];
  unsigned lo,hi;
};
struct Game {
  int n,k;
  Tile cells[288];
};
static_assert(sizeof(Game)==(2+288*19)*4);
extern "C" __global__ void observe(const Game* pool,int* memory,const int* prev,
    const int* reset,float* features,float* legal,float* status
#ifdef LANE_ESTIMATE
    ,int* aggregate
#endif
    ){
  const int i=threadIdx.x,id=blockIdx.x;
  int *state=memory+id*384,*gone=state+32,*took=state+8,*moves=state+320;
  legal+=id*A;features+=id*A*D;status+=id*4;
  __shared__ int active[288],visible[288],counts[10],available,resetting;
  __shared__ Stats s;
  if(i==0){
    resetting=state[0]<0;
    status[0]=status[1]=status[2]=status[3]=0;
    if(!resetting){
      int chosen=moves[prev[id]];
      if(chosen<0||chosen>=pool[state[0]].n||gone[chosen]){
        status[3]=1;resetting=1;
      }else{
        int t=pool[state[0]].cells[chosen].kind;
        ++took[t];gone[chosen]=1;--state[1];
      }
    }
  }
  __syncthreads();
  for(int repeat=0;repeat<2;++repeat){
    if(resetting){
      if(i<288)gone[i]=0;
      if(i<K)took[i]=0;
      if(i==0){state[0]=reset[id];state[1]=pool[state[0]].n;}
    }
    if(i<sizeof(Stats)/sizeof(int))((int*)&s)[i]=0;
    __syncthreads();
    const Game& g=pool[state[0]];
    if(i<K){
      s.held[i]=took[i]%3;s.took[i]=took[i];
      atomicAdd(&s.slot,s.held[i]);
    }
    if(i==0){s.left=state[1];s.types=g.k;}
    const bool live=i<g.n&&!gone[i];
    int mask=0;
    if(live){
      const Tile& c=g.cells[i];
      for(int j=0;j<c.nabove;++j)mask|=(!gone[c.above[j]])<<j;
      active[i]=__popc(mask);
      if(mask==0){
        atomicAdd(&s.free[c.kind],1);atomicAdd(&s.open,1);
        atomicMax(&s.h,c.h);atomicMax(&s.tall[c.kind],c.h);
      }
    }
    __syncthreads();
    if(live){
      const Tile& c=g.cells[i];
      bool seen=bool(((mask<32?c.lo:c.hi)>>(mask&31))&1);
      if(mask&&seen){
        for(int j=0;j<c.nabove;++j)if((mask>>j&1)&&active[c.above[j]])seen=false;
        if(seen){
          atomicAdd(&s.dim[c.kind],1);atomicAdd(&s.known,1);
          if(active[i]==1)atomicAdd(&s.near[c.kind],1);
        }
      }
      visible[i]=seen;
    }
    __syncthreads();
    if(i<K){
      int c=s.held[i],f=s.free[i],p=s.dim[i];
      if(c==2&&f>0)atomicAdd(&s.hit,1);
      if(c==2)atomicAdd(&s.pairs,1);
      if(c+f>=3){atomicAdd(&s.group,1);atomicAdd(&s.can,c);}
      if(c+f<3)atomicAdd(&s.loose,c);
      if(c+f+p<3)atomicAdd(&s.locked,c);
      if(c+f+p>=3)atomicAdd(&s.could,1);
    }
    __syncthreads();
    if(i==0){
      if(s.slot>6)status[3]=2;
      resetting=!s.left||!s.open||(s.slot>=6&&!s.hit);
      if(resetting){
        status[0]=!s.left&&!s.slot?1:-1;
        status[1]=s.left;
        if(repeat)status[3]=3;
      }
    }
    __syncthreads();
    if(resetting)continue;
#ifdef LANE_ESTIMATE
    __shared__ int x[WIDTH];
    if(i<WIDTH)x[i]=0;
    __syncthreads();
    if(i==0)totals(s,x);
    if(i<g.k)suit(s,i,x);
    if(live&&!mask){
      const Tile& c=g.cells[i];
      Action a;
      a.type=c.kind;a.h=c.h;a.load=c.load;a.n=c.nbelow;
      for(int j=0;j<a.n;++j){
        int u=c.below[j];
        a.blockers[j]=active[u];a.visible[j]=visible[u];
        a.label[j]=visible[u]?g.cells[u].kind:-1;
      }
      opening(s,a,x);
    }
    __syncthreads();
    if(i<WIDTH)aggregate[id*WIDTH+i]=x[i];
#endif
    const bool allowed=live && !mask && (!s.hit||s.held[g.cells[i].kind]==2);
    const unsigned ballot=__ballot_sync(~0u,allowed);
    if((i&31)==0)counts[i>>5]=__popc(ballot);
    __syncthreads();
    int rank=__popc(ballot & ((1u<<(i&31))-1u));
    for(int j=0;j<i/32;++j)rank+=counts[j];
    if(allowed&&rank<A)moves[rank]=i;
    if(i==319){available=rank;status[2]=rank;}
    __syncthreads();
    if(i<A){
      legal[i]=i<available?1.f:0.f;
      if(i>=available){
        moves[i]=-1;
        for(int j=0;j<D;++j)features[i*D+j]=0.f;
      }else{
        const Tile& c=g.cells[moves[i]];
        Action a;
        a.type=c.kind;a.h=c.h;a.load=c.load;a.n=c.nbelow;
        for(int j=0;j<a.n;++j){
          int u=c.below[j];
          a.blockers[j]=active[u];a.visible[j]=visible[u];
          a.label[j]=visible[u]?g.cells[u].kind:-1;
          a.childH[j]=g.cells[u].h;
        }
        describe(s,a,features+i*D);
      }
    }
    return;
  }
}
