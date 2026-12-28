// The label is written to a separate target tensor. Geometry, public counts
// and revealed labels alone reach the network's input tensor.
using namespace face;
struct Deck {int n,k; unsigned p[288];};
struct Frame {unsigned id,at,bits[9];};
__device__ __forceinline__ Point pos(unsigned z,int t){
  return {int(z&127u),int((z>>7)&127u),int((z>>14)&255u),t};
}
extern "C" __global__ void encode(const Deck* data,const Frame* frames,const int* ids,
                                  float* x,int* y,int* meta){
  int i=threadIdx.x,b=blockIdx.x;
  const Frame& f=frames[ids[b]];
  const Deck& d=data[f.id];
  __shared__ Hist counts[T+1];
  __shared__ Summary stats;
  __shared__ int known;
  for(int j=i;j<sizeof(counts)/sizeof(int);j+=blockDim.x)((int*)counts)[j]=0;
  if(i<sizeof(Summary)/sizeof(int))((int*)&stats)[i]=0;
  if(!i)known=15;
  __syncthreads();
  const Point p=pos(d.p[f.at],-1);
  if(i<d.n){
    unsigned row=d.p[i];
    bool reported=(f.bits[i>>5]>>(i&31))&1;
    const Point q=pos(row,reported?int(row>>22):-1);
    atomicAdd(&counts[T].n,1);
    if(q.h>p.h)atomicAdd(&counts[T].above,1);
    if(q.h==p.h)atomicAdd(&counts[T].bin[7],1);
    if(q.t>=0)observe(counts[q.t],q.x-p.x,q.y-p.y,q.h,q.h-p.h);
  }
  __syncthreads();
  if(i<T)census(stats,counts[i]);
  __syncthreads();
  if(!i){
    int correct=d.p[f.at]>>22;
    known=stats.distinct>15?stats.distinct:15;
    // Reserve one additional exchangeable category for a new suit in case
    // all available categories have been observed, matching the blind input.
    int rank=0;
    for(int j=0;j<correct;++j)rank+=counts[j].n>0;
    y[b]=counts[correct].n?rank:stats.distinct;
    meta[4*b]=known;
    meta[4*b+1]=stats.distinct;
    meta[4*b+2]=stats.visible;
    meta[4*b+3]=d.n;
  }
  __syncthreads();
  if(i<T){
    int slot=-1;
    if(counts[i].n){
      slot=0;
      for(int j=0;j<i;++j)slot+=counts[j].n>0;
    }else{
      slot=stats.distinct;
      for(int j=0;j<i;++j)slot+=counts[j].n==0;
    }
    float tmp[F];
    features(p,known,counts[T],counts[i],stats,tmp);
    for(int j=0;j<F;++j)x[(b*T+slot)*F+j]=tmp[j];
  }
}
