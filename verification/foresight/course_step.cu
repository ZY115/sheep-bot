// Judge transition, one CUDA block per physical rollout. This unit may use
// hidden geometry. Only the projection in course_view reaches the actor.
namespace course {
#define STEP __device__ __forceinline__
using Paint=unsigned long long;
STEP Paint layer(U32 a,U32 b){
    int dx=x(a)-x(b),dy=y(a)-y(b);
    if(dx<=-8||dx>=8||dy<=-8||dy>=8||z(a)<=z(b))return 0;
    U32 row=dx>=0?(255u<<dx)&255u:255u>>(-dx);
    Paint bits=0x0101010101010101ull*row;
    return dy>=0?bits<<(8*dy):bits>>(8*(-dy));
}
STEP void uncover(const Deck& d,Frame& f,int changed,bool reset){
    int i=threadIdx.x;
    if(i>=d.total||has(f.gone,i))return;
    U32 tile=d.cell[i];
    if(!reset&&i!=changed&&!covers(d.cell[changed],tile))return;
    Paint cover=0;
    // Test live occluders only. Seeing at most 38 covered pixels of 64
    // agrees with the independent native and Python synthetic judges.
    for(int block=0;block<Words;block++){
        int end=d.total-block*32;
        if(end<=0)break;
        U32 todo=~f.gone[block];
        if(end<32)todo&=(1u<<end)-1;
        while(todo){
            int j=__ffs(todo)-1;todo&=todo-1;
            cover|=layer(d.cell[32*block+j],tile);
            if(__popcll(cover)>38)break;
        }
        if(__popcll(cover)>38)break;
    }
    U32 mask=1u<<(i&31);
    if(!cover)atomicOr(f.lit+(i>>5),mask);
    else atomicAnd(f.lit+(i>>5),~mask);
    if(__popcll(cover)<=38)atomicOr(f.known+(i>>5),mask);
}
STEP int strip(Frame& f,bool revival,int last=-1,int at=-1){
    int bit=revival?8:1;
    if(!(f.stock&bit)||f.n<3||(revival&&f.n!=6))return -6;
    int slots[7];
    for(int j=0;j<f.n;j++)slots[j]=f.tray[j];
    if(revival){
        for(int i=6;i>at;i--)slots[i]=slots[i-1];
        slots[at]=last;
    }
    for(int i=0;i<3;i++){
        int p=2*i+(f.rack[2*i]>=0);
        if(f.rack[p]>=0)return -7;
        f.rack[p]=slots[i];
    }
    f.n-=revival?2:3;
    for(int i=0;i<6;i++)f.tray[i]=i<f.n?slots[i+3]:-1;
    f.held=f.last=-1;f.stock&=~bit;
    return 0;
}
STEP int change(const Deck& d,Frame& f,const Byte* after,int act,int& toggle){
    toggle=-1;
    if(act==Move)return strip(f,false);
    if(act==Wash){
        if(!(f.stock&4)||f.mixed)return -8;
        f.held=-1;f.stock&=~4;f.mixed=1;
        for(int i=0;i<Words;i++)f.known[i]=0;
        return 0;
    }
    if(act==Undo){
        if(!(f.stock&2)||f.last<0||!has(f.gone,f.last))return -9;
        int place=0;
        while(place<f.n&&f.tray[place]!=f.last)++place;
        if(place>=f.n)return -10;
        --f.n;--f.past;
        for(int i=place;i<f.n;i++)f.tray[i]=f.tray[i+1];
        f.tray[f.n]=-1;toggle=f.last;clear(f.gone,toggle);
        f.held=f.last;f.last=-1;f.stock&=~2;
        return 0;
    }
    bool revival=act>=Life;
    int j=revival?act-Life:act;
    if(j<0||j>=d.total||j==f.held)return -11;
    f.last=f.held=-1;
    if(!has(f.gone,j)){
        if(!has(f.lit,j))return -12;
        set(f.gone,j);clear(f.lit,j);clear(f.known,j);
        f.last=j;toggle=j;++f.past;
    }else{
        int p=0;while(p<6&&f.rack[p]!=j)p++;
        if(revival||p==6||(!(p&1)&&f.rack[p+1]>=0))return -13;
        f.rack[p]=-1;
    }
    int t=category(d,f,after,j),m=0,at=f.n;
    for(int i=0;i<f.n;i++)if(category(d,f,after,f.tray[i])==t){
        ++m;at=i+1;
    }
    if(m==2){
        if(revival)return -14;
        int z=0;
        for(int i=0;i<f.n;i++)if(category(d,f,after,f.tray[i])!=t)f.tray[z++]=f.tray[i];
        f.n=z;
        for(;z<6;z++)f.tray[z]=-1;
        f.cleared[t]+=3;f.last=-1;
    }else{
        if(revival)return strip(f,true,j,at);
        if(f.n>=6)return -15;
        for(int i=f.n;i>at;i--)f.tray[i]=f.tray[i-1];
        ++f.n;f.tray[at]=j;
    }
    return 0;
}

struct Change {int toggle,error,done;U32 names;};
STEP void step(const Deck& d,Frame& f,const Byte* after,int act,Change& m){
    int i=threadIdx.x;
    if(!i){
        m.error=change(d,f,after,act,m.toggle);
        ++f.turn;
    }
    __syncthreads();
    if(m.error)return;
    if(m.toggle>=0||act==Wash)uncover(d,f,m.toggle,act==Wash);
    __syncthreads();
    if(i<d.total&&has(f.known,i))
        atomicOr(&m.names,1u<<category(d,f,after,i));
    __syncthreads();
    if(!i)f.kinds=bigger(f.kinds,__popc(m.names));
    __syncthreads();
}
STEP int remaining(const Deck& d,const Frame& f){
    int n=d.total;
    for(int i=0;i<Types;i++)n-=f.cleared[i];
    return n;
}
STEP int mismatch(const Frame& a,const Frame& b){
    if(a.id!=b.id||a.turn!=b.turn)return 1;
    for(int j=0;j<Words;j++){
        if(a.gone[j]!=b.gone[j])return 2;
        if(a.lit[j]!=b.lit[j])return 3;
        if(a.known[j]!=b.known[j])return 4;
    }
    if(a.n!=b.n||a.stock!=b.stock||a.mixed!=b.mixed||a.last!=b.last||a.held!=b.held||a.past!=b.past)return 5;
    for(int j=0;j<6;j++)if(a.tray[j]!=b.tray[j]||a.rack[j]!=b.rack[j])return 6;
    for(int j=0;j<Types;j++)if(a.cleared[j]!=b.cleared[j])return 7;
    if(a.kinds!=b.kinds)return 8;
    return 0;
}

// Validate complete trajectories, carrying forward the history of named types.
// Each step starts from the computed CUDA state, not a teacher reset.
extern "C" __global__ void replay(const Deck* pool,const Frame* frames,const int* start,int* results){
    int b=blockIdx.x,i=threadIdx.x;
    const Deck& d=pool[b];
    const Frame* path=frames+start[b];
    __shared__ Frame f;
    __shared__ Change m;
    if(!i){
        f=path[0];m.names=0;m.error=0;m.done=0;
        results[b]=0;
    }
    __syncthreads();
    if(i<d.total&&has(f.known,i))atomicOr(&m.names,1u<<category(d,f,d.after,i));
    __syncthreads();
    for(int j=0;j<d.steps;j++){
        step(d,f,d.after,path[j].best,m);
        if(i==0){
            int err=m.error;
            if(!err&&j+1<d.steps)err=mismatch(f,path[j+1]);
            if(!err&&j+1==d.steps&&remaining(d,f)!=d.left)err=9;
            if(err){results[b]=(j+1)*100+err;m.done=1;}
        }
        __syncthreads();
        if(m.done)return;
    }
}
} // namespace course
