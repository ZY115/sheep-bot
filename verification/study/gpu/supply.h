// Marginals of the seen colours. Counts are from first encounters only:
// previously clicked cards, current bright cards, recognized dim cards.
// This file is compiled as C++ and concatenated into the CUDA simulator.
#ifdef __CUDACC__
#define STOCK_F __device__ __forceinline__
#else
#define STOCK_F inline
#endif
namespace lane {
struct Supply {
  // Strength of a hypothesis, weighted favourably for the *post*-tap tray.
  // Keep the three distributions separate. No model identity is observed.
  struct Vote {
    int total=0,own=0,finish=0,second=0,visible=0,pair=0,gap=0;
    STOCK_F void put(int w,bool self,int c,int lit,int shade){
      total+=w;
      own+=self*w;
      finish+=(c==2)*w;
      second+=(c==1)*w;
      visible+=((c+lit)%3==2)*w;
      pair+=((c+lit+shade)%3==2)*w;
      gap+=(c!=0&&c+lit<3)*w;
    }
    STOCK_F void encode(float* f)const{
      float z=total?4.f/float(total):0;
      f[0]=own*z;f[1]=finish*z;f[2]=second*z;f[3]=visible*z;
      f[4]=pair*z;f[5]=gap*z;
    }
  };

  STOCK_F static void describe(const Stats& s,const Action& a,const Topology& tree,float* f){
    const int type=a.type;
    int target=Topology::level(a.h>1?a.h-1:1);
    int known=0,kinds=0,required=0,excess=0,own=0;
    for(int u=0;u<K;++u){
      const int count=s.took[u]+s.free[u]+s.dim[u];
      known+=count;kinds+=count>0;
      required+=(3-count%3)%3;
      excess+=count>=16;
      if(u==type)own=count;
    }
    // One lower bound follows just from triples. With enough known faces it
    // can force all remaining tiles at a specified hypothetical board size.
    // 240 is a public reference size, never the true size of a hidden deck.
    const int unknown=240-known>required?240-known:required;
    const int n=kinds<15?15:kinds;
    const int average=(unknown+known+n/2)/n;
    Vote balance,local,third;
    int alone=0,twos=0,mass=0,ownClose=0,ownWide=0;
    for(int u=0;u<K;++u){
      const int count=s.took[u]+s.free[u]+s.dim[u];
      if(!count)continue;
      const int missing=(3-count%3)%3;
      const int self=type==u;
      const int held=(s.held[u]+self)%3;
      const int lit=s.free[u]-self;
      int near=0,wide=0;
      for(int j=-5;j<=5;++j){
        int h=j+target;
        if(h<=0||h>=Topology::B)continue;
        int num=tree.heights[u][h];
        wide+=num;
        if(j>=-2&&j<=2)near+=num;
      }
      // If a band has two of a triple, a new card there might close
      // a set even when that colour is globally common. Position at the
      // current estimated height and its neighbours can disagree.
      const int center=tree.heights[u][target];
      const int paired=(center%3==2)*2+(near%3==2)*2+(wide%3==2);
      const int want=average-count;
      const int w=want>missing?want:missing;
      balance.put(w,self,held,lit,s.dim[u]);
      local.put(near*3+wide+center*2,self,held,lit,s.dim[u]);
      third.put(paired+missing,self,held,lit,s.dim[u]);
      mass+=near;
      alone+=near%3==1;twos+=near%3==2;
      if(self){ownClose=near;ownWide=wide;}
    }
    balance.encode(f);local.encode(f+6);third.encode(f+12);
    f[18]=required/16.f;f[19]=(unknown-required)/120.f;
    f[20]=float(unknown<=required);f[21]=excess*.125f;
    f[22]=kinds*.0625f;f[23]=(known-n*own)*.01f;
    f[24]=alone*.125f;f[25]=twos*.125f;f[26]=mass*.025f;
    f[27]=ownClose*.25f;f[28]=ownWide*.125f;
    f[29]=ownClose%3==2;f[30]=ownWide%3==2;
    f[31]=(a.n>0&&a.visible[0]==0)?f[7]:0;
  }
};
}
#undef STOCK_F
