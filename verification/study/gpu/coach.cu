// Training labels only. This translation unit never participates in rendering,
// action sampling, greedy validation, checkpoint export or CPU inference.
struct Tile {
  int kind,h,load,nabove,nbelow,above[6],below[6];
  unsigned lo,hi;
};
struct Game {int n,k;Tile cells[288];};
static_assert(sizeof(Game)==(2+288*19)*4);
constexpr int N=288,W=N/32,K=20;
struct Parents {unsigned word[W];};

// Every cover is mandatory, shared ancestors are counted only once. This
// closure depends on geometry alone and remains valid after legal removals.
extern "C" __global__ void precompute(const Game* pool,Parents* matrix){
  const int i=threadIdx.x,id=blockIdx.x;
  const Game& g=pool[id];
  __shared__ Parents row[N];
  Parents all={};
  const int count=i<g.n?g.cells[i].nabove:0;
  for(int j=0;j<count;++j){
    int p=g.cells[i].above[j];
    all.word[p>>5]|=1u<<(p&31);
  }
  if(i<N)row[i]=all;
  __syncthreads();
  for(int round=0;round<N;++round){
    bool change=false;
    for(int j=0;j<count;++j){
      const int p=g.cells[i].above[j];
      #pragma unroll
      for(int w=0;w<W;++w){
        const unsigned v=row[p].word[w];
        change|=(v&~all.word[w])!=0;
        all.word[w]|=v;
      }
    }
    if(!__syncthreads_or(change))break;
    if(i<N)row[i]=all;
    __syncthreads();
  }
  if(i<N)matrix[id*N+i]=all;
}

extern "C" __global__ void truth(const Game* pool,const int* memory,
                                 const Parents* matrix,float* features,int* hints){
  const int i=threadIdx.x,id=blockIdx.x;
  const int* state=memory+384*id;
  const int* took=state+8;
  const int* gone=state+32;
  const Game& g=pool[state[0]];
  matrix+=state[0]*N;
  __shared__ int type[N],distance[N],stock[K][10],second[K],third[K];
  __shared__ unsigned removed[W];
  const bool live=i<g.n&&!gone[i];
  unsigned mask=__ballot_sync(~0u,!live);
  if(i<N && !(i&31))removed[i>>5]=mask;
  if(i<K*10)stock[i/10][i%10]=0;
  __syncthreads();
  if(i<N){
    int d=0;
    if(live){
      #pragma unroll
      for(int w=0;w<W;++w)d+=__popc(matrix[i].word[w]&~removed[w]);
      int suit=g.cells[i].kind;
      int bin=d<4?d:d<=5?4:d<=8?5:d<=13?6:d<=21?7:d<=34?8:9;
      atomicAdd(&stock[suit][bin],1);
    }
    type[i]=live?g.cells[i].kind:-1;
    distance[i]=live?d:999;
  }
  __syncthreads();
  if(i<K){
    int low=64,mid=64,high=64;
    for(int j=0;j<g.n;++j)if(type[j]==i){
      const int x=distance[j];
      high=min(high,max(mid,x));
      mid=min(mid,max(low,x));
      low=min(low,x);
    }
    second[i]=mid;third[i]=high;
    float* f=features+16*(K*id+i);
    const int have=took[i]%3;
    int total=0;
    for(int c=0;c<10;++c){
      total+=stock[i][c];
      f[c]=(c<=3?.5f:.25f)*stock[i][c];
    }
    f[10]=have==1;f[11]=have==2;
    f[12]=total*.0625f;
    f[13]=total?low*.03125f:0;
    f[14]=total>1?mid*.03125f:0;
    f[15]=total>2?high*.03125f:0;
  }
  __syncthreads();
  if(i>=64)return;
  const int a=state[320+i];
  if(a<0){hints[64*id+i]=0;return;}
  const int t=type[a],have=took[t]%3;
  const int need=have==2?0:have==1?second[t]:third[t];
  int one=0,any=0,same=0,pair=0,hit=0,credit=0;
  int near=0,mid=0,all=0;
  for(int j=0;j<g.n;++j){
    if(type[j]<0||!(matrix[j].word[a>>5]&(1u<<(a&31))))continue;
    int d=distance[j],u=type[j];
    ++all;near+=d<=3;mid+=d<=12;
    const int bar=u==t?(have+1)%3:took[u]%3;
    const int free=stock[u][0]-int(u==t);
    if(d==1){
      ++one;
      same|=u==t;
      pair|=bar>0;
      hit|=bar==2;
      credit|=(bar+free)%3==2;
    }
    any|=d<=4&&u==t;
  }
  int bits[]={need<=1,need<=3,need<=6,need<=12,one>0,one>1,same,any,
              pair,hit,credit,near>=2,mid>=4,all>=8,all>=24,all>=48};
  int code=0;
  #pragma unroll
  for(int j=0;j<16;++j)code|=bits[j]<<j;
  hints[64*id+i]=code;
}
