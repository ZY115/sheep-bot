// Fully closed-loop device judge. The actor sees only a masked matrix of
// public action features. The remaining counts and checks are for the loss.
namespace course {
constexpr int Stride=544,Idle=-5000,Summary=16;
struct Branch {
    Deck d;
    Frame f;
    U32 seed,names;
    int status,first,original,originalStock,peak,duration[4],unavoidable,exhausted;
};
static_assert(sizeof(Branch)<=Stride*4);
STEP U32 next(U32& a){
    a^=a<<13;a^=a>>17;a^=a<<5;return a;
}
STEP int below(U32& a,int hi){
    return int((Paint(next(a))*unsigned(hi))>>32);
}
STEP void prepare_world(Branch& v,int regime){
    if(!regime||(!v.f.mixed&&regime==1))return;
    // Only the latent assignments change. For a local permutation keep
    // colors grouped by three consecutive physical levels in the judge.
    U32 stream=v.seed^0x1aea9b5du;if(!stream)stream=7;
    int first[96];for(int j=0;j<96;j++)first[j]=-1;
    int size[96];for(int j=0;j<96;j++)size[j]=0;
    int ids[N],bucket[96],n=0;
    for(int i=0;i<v.d.total;i++)if(!has(v.f.known,i)&&!has(v.f.gone,i)){
        int group=regime==2&&!v.f.mixed?z(v.d.cell[i])/3:0;
        ++size[group];
    }
    for(int j=0;j<96;j++){bucket[j]=first[j]=n;n+=size[j];}
    for(int i=0;i<v.d.total;i++)if(!has(v.f.known,i)&&!has(v.f.gone,i)){
        int group=regime==2&&!v.f.mixed?z(v.d.cell[i])/3:0;
        ids[bucket[group]++]=i;
    }
    for(int b=0;b<96;b++)for(int j=size[b]-1;j>0;j--){
        int a=ids[first[b]+j],c=ids[first[b]+below(stream,j+1)];
        if(v.f.mixed){
            Byte t=v.d.after[a];v.d.after[a]=v.d.after[c];v.d.after[c]=t;
        }else{
            U32 diff=(v.d.cell[a]^v.d.cell[c])&(31u<<26);
            v.d.cell[a]^=diff;v.d.cell[c]^=diff;
        }
    }
}
STEP void wash(Branch& v){
    // The order is defined for every position before dropping cards which
    // have already left. Branches sharing a seed use compatible permutations.
    U32 s=v.seed?v.seed:9238741u;
    int order[N];
    for(int j=0;j<v.d.total;j++){
        v.d.after[j]=face(v.d.cell[j]);
        int k=below(s,j+1);
        if(k<j)order[j]=order[k];
        order[k]=j;
    }
    int k=0;
    for(int i=0;i<v.d.total;i++)if(!has(v.f.gone,i)){
        while(k<v.d.total&&has(v.f.gone,order[k]))++k;
        v.d.after[i]=face(v.d.cell[order[k++]]);
    }
}

extern "C" __global__ void start(const Deck* decks,const Frame* frames,const int* roots,
                                  const int* seeds,const int* regimes,int* states){
    int j=blockIdx.x,i=threadIdx.x;
    Branch& v=*(Branch*)(states+Stride*j);
    const auto& src=frames[roots[j]];
    const auto& d=decks[src.id-decks[0].id];
    for(int k=i;k<sizeof(Deck)/4;k+=blockDim.x)((int*)&v.d)[k]=((const int*)&d)[k];
    if(i<sizeof(Frame)/4)((int*)&v.f)[i]=((const int*)&src)[i];
    if(i==0){
        v.seed=seeds[j];v.names=0;v.status=0;v.first=src.turn;
        v.original=remaining(d,src);v.originalStock=src.stock;v.peak=src.n;
        for(int t=0;t<4;t++)v.duration[t]=-1;
        v.unavoidable=v.exhausted=0;
    }
    __syncthreads();
    if(i<d.total&&(has(src.gone,i)||has(src.known,i)))atomicOr(&v.names,1u<<category(d,src,d.after,i));
    __syncthreads();
    if(!i){
        // A past shuffle may have erased earlier exposed but uncollected types.
        if(src.mixed){
            int k=roots[j]-1;
            while(k>=0&&frames[k].id==src.id&&frames[k].mixed)--k;
            if(k>=0&&frames[k].id==src.id)for(int r=0;r<d.total;r++)
                if(has(frames[k].known,r))v.names|=1u<<face(d.cell[r]);
        }
        prepare_world(v,regimes[j]);
    }
}

extern "C" __global__ void turn(int* states,const int* picks,const int* indices,
                                actor::Scalar* contexts,actor::Scalar* features,int* maps,
                                int* scores,int* errors){
    int j=blockIdx.x,i=threadIdx.x,ix=indices[j],a=picks[j];
    Branch& v=*(Branch*)(states+ix*Stride);
    __shared__ Workspace w;
    __shared__ Change m;
    int* map=maps+actor::Actions*j;
    int* summary=scores+Summary*ix;
    int* err=errors+ix;
    if(i<actor::Actions)map[i]=Out;
    if(i==0){m.names=v.names;m.done=v.status;m.error=0;}
    __syncthreads();
    if(m.done)return;
    if(a!=Idle){
        if(i==0&&a==Wash)wash(v);
        __syncthreads();
        step(v.d,v.f,v.d.after,a,m);
        if(i==0){
            v.names=m.names;
            if(m.error){*err=m.error;m.done=3;}
            if(remaining(v.d,v.f)==0)m.done=1;
            int depth=v.f.turn-v.first;
            if(depth>v.d.total+22){*err=-17;m.done=3;}
            v.peak=bigger(v.peak,v.f.n);
            if(a<0||a>=Life){
                int index=a>=Life?3:-a-101;
                if(index>=0&&index<4)v.duration[index]=depth;
            }
            if(v.f.n==6&&!(v.f.stock&9)){
                int pair=0;
                for(int k=0;k<5;k++)pair+=category(v.d,v.f,v.d.after,v.f.tray[k])==category(v.d,v.f,v.d.after,v.f.tray[k+1]);
                v.unavoidable+=!pair&&(!(v.f.stock&2)||v.f.last<0);
            }
        }
        __syncthreads();
    }
    if(!m.done){
        if(project(v.d,v.f,v.d.after,w)){
            choices(w,contexts+j*actor::C,features+j*actor::Actions*actor::F,map,err);
            __syncthreads();
            if(i==0&&map[0]==Out)m.done=2;
        }else if(i==0){*err=1;m.done=3;}
    }
    __syncthreads();
    if(i==0){
        v.status=m.done;
        summary[0]=m.done;summary[1]=remaining(v.d,v.f);summary[2]=v.f.turn-v.first;
        summary[3]=v.f.stock;summary[4]=v.original;summary[5]=v.originalStock;
        summary[6]=v.peak;summary[7]=v.unavoidable;
        for(int k=0;k<4;k++)summary[8+k]=v.duration[k];
        summary[12]=v.f.n;summary[13]=v.f.past;summary[14]=v.f.turn;summary[15]=v.f.mixed;
    }
}
} // namespace course
