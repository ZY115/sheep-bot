// Statistic of *observed* suits and estimated support. Never feed the suit
// of a face-down card to put(). Both the simulator and CPU use this header.
#ifdef __CUDACC__
#define TOPO_F __device__ __forceinline__
#define TOPO_ADD(t,v) atomicAdd(&(t),(v))
#define TOPO_MAX(t,v) atomicMax(&(t),(v))
#else
#define TOPO_F inline
#define TOPO_ADD(t,v) (t)+=(v)
#define TOPO_MAX(t,v) (t)=std::max(t,v)
#endif
namespace lane {
constexpr int Whole=128;
struct Topology {
  static constexpr int B=32;
  int heights[K][B],total[B],naked[K],opens[K],lift[K],load[K],ready[K];
  int reserves,stored,quick,above,loose,chains,fresh,depth;
  TOPO_F static int level(int h){return h<B?h:B-1;}
  TOPO_F void put(int t,int h){
    const int b=level(h);
    TOPO_ADD(heights[t][b],1);
    TOPO_ADD(total[b],1);
  }
  TOPO_F void offer(const Stats& s,int t,int h,int weight,int n,int count,int hidden){
    const int bank=!n,looseSuit=s.held[t]+s.free[t]<3;
    TOPO_ADD(naked[t],bank);
    TOPO_ADD(opens[t],int(count>0));
    TOPO_ADD(lift[t],count);
    TOPO_ADD(load[t],weight/5);
    TOPO_MAX(ready[t],count?h:0);
    TOPO_ADD(reserves,bank);
    TOPO_ADD(stored,int(bank&&s.held[t]==2));
    TOPO_ADD(quick,int(count&&s.held[t]==2));
    TOPO_ADD(above,int(s.h==h));
    TOPO_ADD(loose,looseSuit*int(count>0));
    TOPO_ADD(chains,int(n==1&&count>0));
    TOPO_ADD(fresh,hidden);
    TOPO_ADD(depth,h);
  }
  TOPO_F void encode(const Stats& s,const Action& a,float* x)const{
    const int t=a.type,c=s.held[t],f=s.free[t],n=c+f,m=level(a.h);
    const int energy=6-s.slot,late=a.n==0,other=s.can-(n>=3?c:0);
    int here=heights[t][m]-1,up=0,down=0,out=0;
    for(int i=1;i<=3;++i){
      if(m>=i)down+=heights[t][m-i];
      if(m+i<B)up+=heights[t][m+i];
    }
    const int hit=c==2,expose=int(x[48]),newFace=int(x[64]);
    x[80]=reserves*.2f; x[81]=stored; x[82]=quick; x[83]=above*.25f;
    x[84]=loose*.125f; x[85]=chains*.125f; x[86]=fresh*.125f;
    x[87]=depth/(20.f*s.open);
    x[88]=late; x[89]=late&&hit; x[90]=late&&!hit&&n>=3;
    x[91]=naked[t]; x[92]=naked[t]-late; x[93]=opens[t]-(expose>0);
    x[94]=lift[t]-expose; x[95]=(load[t]-a.load/5)*.2f;
    x[96]=(a.h-ready[t])*.1f; x[97]=a.h==ready[t]; x[98]=a.h==1&&hit;
    x[99]=!late&&stored; x[100]=!hit&&stored; x[101]=!hit&&quick;
    x[102]=hit&&newFace; x[103]=hit&&expose; x[104]=n>3&&naked[t]>0;
    x[105]=energy>=1&&s.hit>0; x[106]=energy==0; x[107]=s.can*.25f+energy*.25f;
    x[108]=other; x[109]=energy+other>=2; x[110]=n>=3&&energy>=2-c;
    x[111]=n==2&&s.near[t]&&energy>=2-c;
    x[112]=here; x[113]=up; x[114]=down; x[115]=total[m]*.0625f;
    x[116]=(here+up+down)*.25f; x[117]=(s.took[t]+s.free[t]+s.dim[t]-1-here-up-down)*.125f;
    x[118]=((here+1)%3)==0; x[119]=((here+up+down+1)%3)==0;
    for(int k=120;k<Whole;++k)x[k]=0;
    for(int j=0;j<a.n;++j){
      const int b=a.blockers[j],z=level(a.childH[j]);
      if(b==1){
        x[120]+=(a.h-a.childH[j])*.25f;
        x[121]+=a.childH[j]==1;
        if(!a.visible[j]){
          x[122]+=heights[t][z]; x[123]+=total[z]*.0625f;
          out+=z==m-1;
        }else{
          const int u=a.label[j],ex=s.free[u]+s.held[u]-(hit&&u==t?3:0);
          x[124]+=ex==2&&naked[u]>0;
          x[125]+=ex==2&&other+energy>=2;
        }
      }else if(b==2&&!a.visible[j])++x[126];
    }
    x[127]=out;
  }
};
} // namespace lane
#undef TOPO_ADD
#undef TOPO_MAX
#undef TOPO_F
