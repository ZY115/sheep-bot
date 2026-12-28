// Geometry projection for teacher frames and for subsequent CUDA rollouts.
// The CUDA actor only receives actor::Visible through context/describe.
namespace course {
constexpr int Threads=352;
struct Workspace {
    actor::Visible q;
    int uid[actor::Capacity],action[actor::Capacity+3];
    int cells[actor::Capacity],occupied[actor::Capacity];
    U32 history[N];
    int live,visible,tops,capacity;
};
__device__ __forceinline__ int category(const Deck& d,const Frame& f,const Byte* after,int i){
    return f.mixed?int(after[i]):face(d.cell[i]);
}

__device__ __forceinline__ bool project(const Deck& d,const Frame& f,const Byte* after,
                                       Workspace& v){
    int i=threadIdx.x;
    auto& q=v.q;
    int present=0,position=0;
    for(int j=0;j<Words;j++){
        unsigned m=f.known[j];
        present+=__popc(m);
        if(j<(i>>5))position+=__popc(m);
        if(j==(i>>5))position+=__popc(m&((1u<<(i&31))-1u));
    }
    if(present>actor::Capacity-6)return false;
    if(i==0){
        q.n=f.n;q.kinds=f.kinds;q.past=f.past;q.stock=f.stock;q.mixed=f.mixed;
        q.last=f.last<0?-1:category(d,f,after,f.last);
        q.lx=f.last<0?0:x(d.cell[f.last]);q.ly=f.last<0?0:y(d.cell[f.last]);
        int cursor=present;
        for(int j=0;j<6;j++)if(f.rack[j]>=0){
            int h=f.rack[j];
            int light=(j&1)||f.rack[j+1]<0;
            // Isolated spare locations are normalized. Unknown columns of
            // single cards must not change the features.
            q.u[cursor]={1000+(j/2)*16,0,category(d,f,after,h),-1,light,1,0,0,0,0,0,-1};
            v.uid[cursor]=h;++cursor;
        }
        q.count=cursor;v.visible=present;
    }
    if(i<f.n)q.tray[i]=category(d,f,after,f.tray[i]);
    if(i<actor::K)q.cleared[i]=f.cleared[i];
    if(i<d.total&&has(f.known,i)){
        U32 c=d.cell[i];
        int lit=has(f.lit,i);
        v.uid[position]=i;
        v.cells[position]=c;
        q.u[position]={x(c),y(c),category(d,f,after,i),lit?pile(c):0,lit,0,int(f.held==i),0,0,0,0,-1};
    }
    if(i<N){
        // Positions already clicked are in public history. Exclude their
        // true layer numbers and all geometry of unknown live cards.
        v.history[i]=(i<d.total&&has(f.gone,i))?(1u<<16)|(d.cell[i]&16383u):0u;
    }
    __syncthreads();
    if(i<q.count){
        auto& t=q.u[i];
        if(i<present){
            if(!t.open)for(int j=0;j<present;j++){
                if(!q.u[j].open&&covers(v.cells[j],v.cells[i])){t.hiddenAbove=1;break;}
            }
            if(t.open)for(int j=0;j<d.total;j++){
                U32 c=v.history[j];
                if(c){
                    int a=norm(x(c)-t.x),b=norm(y(c)-t.y);
                    t.played+=a<8&&b<8;
                    t.nearby+=a<13&&b<13;
                }
            }
        }
        q.project(i);
    }
    __syncthreads();
    if(i<actor::K)q.suit(i);
    __syncthreads();
    if(i==0)q.summary();
    __syncthreads();
    if(i<q.count)v.action[i]=q.option(i);
    if(i<3){
        int act=actor::M-i;
        v.action[q.count+i]=q.can(act)?act:actor::Stop;
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ bool before(const actor::Visible& q,int a,int b){
    if(a<0||b<0)return a<b;
    const actor::Token& u=q.u[a>=Life?a-Life:a];
    const actor::Token& v=q.u[b>=Life?b-Life:b];
    if(u.side!=v.side)return u.side<v.side;
    if(u.y!=v.y)return u.y<v.y;
    return u.x<v.x;
}

__device__ __forceinline__ void choices(Workspace& v,actor::Scalar* ctx,actor::Scalar* features,
                                       int* map,int* status){
    int i=threadIdx.x;
    auto& q=v.q;
    if(i==0)q.context(ctx);
    if(i<actor::Actions)map[i]=Out;
    __syncthreads();
    if(i<q.count+3&&v.action[i]!=Out){
        int a=v.action[i],rank=0;
        for(int j=0;j<q.count+3;j++){
            int t=v.action[j];
            if(t!=Out&&before(q,t,a))++rank;
        }
        if(rank>=actor::Actions)atomicOr(status,2);
        else{
            int h=a<0?a:a>=Life?Life+v.uid[a-Life]:v.uid[a];
            map[rank]=h;
            q.describe(a,features+rank*actor::F);
        }
    }
    __syncthreads();
    if(i<actor::Actions&&map[i]==Out)for(int j=0;j<actor::F;j++)
        features[i*actor::F+j]=0;
}

extern "C" __global__ void encode(const Deck* pool,const Frame* frames,const int* ids,actor::Scalar* context,
                                  actor::Scalar* features,int* map,int* status){
    int b=blockIdx.x;
    const Frame& f=frames[ids[b]];
    const Deck& d=pool[f.id-pool[0].id];
    __shared__ Workspace temp;
    if(project(d,f,d.after,temp))
        choices(temp,context+b*actor::C,features+b*actor::Actions*actor::F,map+b*actor::Actions,status+b);
    else if(!threadIdx.x)status[b]=1;
}
} // namespace course
