// One block already holds the public projection. Use only its current
// revealed faces, their partial order and the legal physical-to-row map.
struct Workspace : Capacity {
  int location[Width],size;
  __device__ __forceinline__ void render(const Roof& sky,const Stats& q,int n,
      const int* gone,const int* active,int* ids,int* sizes,int available,
      const int* moves,float* base){
    int i=threadIdx.x;
    bool live=i<n&&!gone[i]&&sky.tag[i]>=0;
    unsigned mask=__ballot_sync(~0u,live);
    if((i&31)==0)sizes[i>>5]=__popc(mask);
    if(i==0){legal=0;num=0;bright=0;}
    if(i<K)color[i]=0;
    if(i<9)out[i]=0;
    __syncthreads();
    int j=__popc(mask&((1u<<(i&31))-1u));
    for(int k=0;k<i/32;++k)j+=sizes[k];
    if(i==319)size=j;
    if(live&&j<Width){ids[i]=j;location[j]=i;}
    __syncthreads();
    const int rows=min(A,available);
    if(i<K)atomicAdd(&bright,(q.free[i]+q.held[i])/3);
    __syncthreads();
    if(size>Width&&bright>=3&&available<=Width){
      if(i<n){
        int a=-1,b=-1,m=0;
        if(live&&active[i])for(int k=0;k<n;++k)
          if(!gone[k]&&sky.tag[k]>=0&&cover(sky.piece[k],sky.piece[i])){
            if(m==0)a=k;else b=k;
            if(++m>2)break;
          }
        ids[i]=live?face(sky.tag[i],!active[i],a,b,m):0;
      }
      __syncthreads();
      if(i<rows){
        atomicOr(&legal,bit(i));
        qualify(i,shortPath(moves[i],ids,n,q),7-q.slot);
      }
      __syncthreads();
      if(!i)extend();
      __syncthreads();
      if(i<rows)encode(i,base+i*::Columns+192);
      return;
    }
    if(size>Width||size==0){
      if(i<rows)for(int k=0;k<Columns;++k)base[::Columns*i+192+k]=0;
      return;
    }
    if(i<rows)atomicOr(&legal,bit(ids[moves[i]]));
    __syncthreads();
    if(q.slot<=1&&q.group>=3){
      if(i<9)out[i]=legal;
    }else{
      // Bit-parallel transitive closure. A dim face with no observed
      // parent and each of its dependents are unsupported.
      Bits reach=0;
      if(i<size){
        int u=location[i],target=sky.piece[u];
        for(int k=0;k<size;++k)if(cover(sky.piece[location[k]],target))reach|=bit(k);
        reach=(bool(reach)==bool(active[u]))?(reach|bit(i)):0;
        closure[i]=reach;
      }
      __syncthreads();
      for(int pass=0;pass<6;++pass){
        Bits next=reach;
        for(Bits u=reach&~(i<size?bit(i):0ull);u;u&=u-1){
          Bits parent=closure[first(u)];
          if(!parent){next=0;break;}
          next|=parent;
        }
        bool different=next!=reach;
        if(!__syncthreads_or(different))break;
        if(different)closure[i]=reach=next;
        __syncthreads();
      }
      if(reach)atomicOr(color+sky.tag[location[i]],bit(i));
      __syncthreads();
      int room=7-q.slot;
      if(i<K)enumerate(i,q.held[i],room);
      __syncthreads();
      if(bright>=3){
        if(!i)extend();
      }else if(num<=Limit){
        if(i<num&&records[i].initial)put(0,open(records[i],room));
        for(int k=i;k<num*num;k+=blockDim.x){
          const auto& a=records[k/num];
          if(!a.initial)continue;
          Allowed x=open(a,room);
          if(x.free)pair(a,x,records[k%num],room);
        }
      }
    }
    __syncthreads();
    if(i<rows)encode(ids[moves[i]],base+i*::Columns+192);
  }
};
