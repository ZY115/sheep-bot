// NVRTC translation unit. One CTA per game. features.h is prepended by cuda.py.
using namespace lane;
#ifdef LANE_LINKS
constexpr int Columns=288;
#elif defined(LANE_DISTRICT)
constexpr int Columns=256;
#elif defined(LANE_TACTICAL)
constexpr int Columns=224;
#elif defined(LANE_SKY)
constexpr int Columns=192;
#elif defined(LANE_PLUS)
constexpr int Columns=Whole;
#else
constexpr int Columns=D;
#endif
struct Tile {
  int kind,h,load,nabove,nbelow,above[6],below[6];
  unsigned lo,hi;
};
struct Game {
  int n,k;
  Tile cells[288];
};
static_assert(sizeof(Game)==(2+288*19)*4);
#ifdef LANE_SURFACE
// Direct cover edges suffice for legality. For a face's area *all* higher
// overlapping tiles matter, including those that are covered themselves.
__device__ __forceinline__ unsigned long long cover(int top,int low){
  if(!top||((top>>14)&255)>=((low>>14)&255))return 0;
  int dx=(top&127)-(low&127),dy=((top>>7)&127)-((low>>7)&127);
  if(dx<=-8||dx>=8||dy<=-8||dy>=8)return 0;
  unsigned row=dx>=0?(255u<<dx)&255u:255u>>(-dx);
  unsigned long long pixels=0x0101010101010101ull*row;
  return dy>=0?pixels<<(8*dy):pixels>>(8*(-dy));
}
#endif
// SKYLINE_DATATYPE
// CAPACITY_DATATYPE
extern "C" __global__ void observe(const Game* pool,int* memory,const int* prev,
    const int* reset,float* features,float* legal,float* status
#ifdef LANE_HANDOFF
    ,const int* starting
#endif
#ifdef LANE_ESTIMATE
    ,int* aggregate
#endif
    ){
  const int i=threadIdx.x,id=blockIdx.x;
  int *state=memory+id*384,*gone=state+32,*took=state+8,*moves=state+320;
  legal+=id*A;features+=id*A*Columns;status+=id*4;
  __shared__ int active[288],visible[288],counts[10],available,resetting;
  __shared__ Stats s;
#ifdef LANE_SKY
  __shared__ Roof roof;
#endif
#ifdef LANE_CAPACITY
  __shared__ Workspace space;
#endif
#ifdef LANE_LINKS
  __shared__ int opener[A];
#endif
#ifdef LANE_PLUS
  __shared__ Topology topo;
#endif
#ifdef LANE_SURFACE
  __shared__ int footprint[288],seenFace[288],exposed[288],shade[288],dimmer;
#endif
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
#ifdef LANE_HANDOFF
      // The public view, action map and features are recomputed on every reset.
      if(i<320)state[i]=starting[320LL*reset[id]+i];
#else
      if(i<288)gone[i]=0;
      if(i<K)took[i]=0;
      if(i==0){state[0]=reset[id];state[1]=pool[state[0]].n;}
#endif
    }
    if(i<sizeof(Stats)/sizeof(int))((int*)&s)[i]=0;
#ifdef LANE_PLUS
    for(int k=i;k<sizeof(Topology)/sizeof(int);k+=blockDim.x)((int*)&topo)[k]=0;
#endif
    __syncthreads();
    const Game& g=pool[state[0]];
    if(i<K){
      s.held[i]=took[i]%3;s.took[i]=took[i];
      atomicAdd(&s.slot,s.held[i]);
    }
    if(i==0){s.left=state[1];s.types=g.k;}
    const bool live=i<g.n&&!gone[i];
#ifdef LANE_SURFACE
    if(i<288)footprint[i]=live?g.cells[i].load:0;
    if(!i)dimmer=0;
#endif
    int mask=0;
    if(live){
      const Tile& c=g.cells[i];
      for(int j=0;j<c.nabove;++j)mask|=(!gone[c.above[j]])<<j;
      active[i]=__popc(mask);
      if(mask==0){
        atomicAdd(&s.free[c.kind],1);atomicAdd(&s.open,1);
#ifndef LANE_SKY
        atomicMax(&s.h,c.h);atomicMax(&s.tall[c.kind],c.h);
#endif
      }
    }
    __syncthreads();
#ifdef LANE_SURFACE
    if(i<288){
      bool seen=live&&!mask;
      if(live&&mask){
        const Tile& c=g.cells[i];
        bool tryFace=((mask<32?c.lo:c.hi)>>(mask&31))&1;
#ifdef LANE_QUADRANTS
        // Synthetic sensor only. Never pass the pool index, this code,
        // unrecognized faces or the per-tile coverage to the actor.
        int code=LANE_QUADRANTS;
        if(code==16){
          unsigned x=(unsigned(state[0])+13u)*0x9e3779b9u,k=x>>29;
          code=k<2?0:k>=6?15:((x>>20)&15u);
        }
        tryFace|=code!=0;
#endif
        if(tryFace){
          unsigned long long area=0;
          for(int j=0;j<g.n&&area!=~0ull;++j)area|=cover(footprint[j],c.load);
          seen=__popcll(area)<=38;
#ifdef LANE_QUADRANTS
          if(!seen&&__popcll(area)<=48)for(int q=0;q<4;++q){
            auto quadrant=0x0f0f0f0full<<((q&1)*4+(q>>1)*32);
            seen|=(code&(1<<q))&&!(area&quadrant);
          }
#endif
        }
      }
      seenFace[i]=seen;
    }
    __syncthreads();
#ifdef LANE_SKY
    roof.project(g,gone,active,seenFace,footprint,exposed,shade,dimmer,s,counts);
#else
    if(live&&mask&&seenFace[i]){
      int parents=0;
      for(int j=0;j<g.n;++j)if(seenFace[j]&&cover(footprint[j],footprint[i])){
        if(active[j]){parents=0;break;}
        ++parents;
      }
      if(parents&&parents<=6){
        const int t=g.cells[i].kind;
        atomicAdd(&s.dim[t],1);atomicAdd(&s.known,1);
        if(parents==1)atomicAdd(&s.near[t],1);
        shade[i]=parents;exposed[atomicAdd(&dimmer,1)]=i;
      }
    }
#endif
#else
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
#endif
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
      resetting=!state[1]||!s.open||(s.slot>=6&&!s.hit);
      if(resetting){
        status[0]=!state[1]&&!s.slot?1:-1;
        status[1]=state[1];
        if(repeat)status[3]=3;
      }
    }
    __syncthreads();
    if(resetting)continue;
#ifdef LANE_PLUS
    if(i<g.n&&(!live||!mask||visible[i])){
      const Tile& c=g.cells[i];
      topo.put(c.kind,c.h);
      if(live&&!mask){
        int count=0,hidden=0;
        for(int j=0;j<c.nbelow;++j){
          const int u=c.below[j];
          if(active[u]==1){++count;hidden+=!visible[u];}
        }
        topo.offer(s,c.kind,c.h,c.load,c.nbelow,count,hidden);
      }
    }
    __syncthreads();
#endif
#if defined(LANE_SURFACE) && !defined(LANE_SKY)
    if(i==0)Surface::geometry(s);
    __syncthreads();
#endif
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
#ifdef LANE_RELAXED
    // At six slots only a capture is legal. With space left a later
    // capture of a newly exposed copy can be strictly better.
    const bool allowed=live && !mask && (s.slot<6||s.held[g.cells[i].kind]==2);
#else
    const bool allowed=live && !mask && (!s.hit||s.held[g.cells[i].kind]==2);
#endif
    const unsigned ballot=__ballot_sync(~0u,allowed);
    if((i&31)==0)counts[i>>5]=__popc(ballot);
    __syncthreads();
    int rank=__popc(ballot & ((1u<<(i&31))-1u));
    for(int j=0;j<i/32;++j)rank+=counts[j];
    if(allowed&&rank<A)moves[rank]=i;
    if(i==319){available=rank;status[2]=rank;}
    __syncthreads();
#ifdef LANE_LINKS
    // Only relative edge labels, never a column number as an input.
    const int width=min(available,A);
    if(i<width){
      int flags=0;
      for(int k=0;k<dimmer;++k){
        int u=exposed[k];
        if(shade[u]==1&&cover(roof.piece[moves[i]],roof.piece[u]))flags|=1<<roof.tag[u];
      }
      opener[i]=flags;
    }
    __syncthreads();
    for(int pair=i;pair<width*A;pair+=blockDim.x){
      int a=pair/A,b=pair%A,edge=0;
      if(b<width){
        int u=moves[a],v=moves[b];
        Surface p=Surface::unpack(roof.piece[u]),q=Surface::unpack(roof.piece[v]);
        bool both=false;
        if(abs(p.x-q.x)<16&&abs(p.y-q.y)<16&&u!=v)for(int k=0;k<dimmer;++k){
          int j=exposed[k];
          if(shade[j]==2&&cover(roof.piece[u],roof.piece[j])&&cover(roof.piece[v],roof.piece[j])){
            both=true;break;
          }
        }
        edge=relation(roof.tag[u],roof.tag[v],opener[a],opener[b],p.x-q.x,p.y-q.y,
                      both,roof.up[u]==roof.up[v],u==v);
      }
      features[a*Columns+224+b]=float(edge);
    }
    __syncthreads();
#endif
    if(i<A){
      legal[i]=i<available?1.f:0.f;
      if(i>=available){
        moves[i]=-1;
        for(int j=0;j<Columns;++j)features[i*Columns+j]=0.f;
      }else{
        const Tile& c=g.cells[moves[i]];
        Action a;
#ifdef LANE_SKY
        roof.render(moves[i],g.n,gone,active,exposed,shade,dimmer,s,features+i*Columns);
#elif defined(LANE_SURFACE)
        a.type=c.kind;a.h=c.h;a.n=0;
        // A currently bright tile has no remaining ancestors. Only already
        // visible cards can be represented as known children.
        for(int j=0;j<dimmer;++j){
          int u=exposed[j];
          if(!cover(c.load,footprint[u]))continue;
          if(a.n==6){status[3]=4;break;}
          int slot=a.n++;
          a.blockers[slot]=shade[u];a.visible[slot]=1;
          a.label[slot]=g.cells[u].kind;
          a.childH[slot]=0;
        }
        Surface::unpack(c.load).encode(s,a,features+i*D);
#else
        a.type=c.kind;a.h=c.h;a.load=c.load;a.n=c.nbelow;
        for(int j=0;j<a.n;++j){
          int u=c.below[j];
          a.blockers[j]=active[u];a.visible[j]=visible[u];
          a.label[j]=visible[u]?g.cells[u].kind:-1;
          a.childH[j]=g.cells[u].h;
        }
        describe(s,a,features+i*Columns);
#ifdef LANE_PLUS
        topo.encode(s,a,features+i*Columns);
#endif
#endif
      }
    }
#ifdef LANE_CAPACITY
    __syncthreads();
    space.render(roof,s,g.n,gone,active,visible,counts,available,moves,features);
#endif
    return;
  }
}
