// Identical feature map for GPU simulation and host inference. Child labels
// are passed in only when already visible. Never read a deck/seed identifier.
#ifndef __CUDACC__
#define SHEEP_F inline
#else
#define SHEEP_F __device__ __forceinline__
#endif
namespace lane {
constexpr int K=20,D=80,A=64;
struct Stats {
  int held[K],free[K],dim[K],near[K],tall[K],took[K];
  int slot,left,open,types,h,hit,pairs,can,group,loose,locked,could,known;
};
struct Action {
  int type,h,load,n;
  int blockers[6],visible[6],label[6],childH[6];
};
SHEEP_F void describe(const Stats& s,const Action& a,float* x){
  for(int j=0;j<D;++j)x[j]=0;
  const int t=a.type,c=s.held[t],f=s.free[t],p=s.dim[t],near=s.near[t],n=c+f;
  const int alone=n<3;
  // Screen-level congestion and the supply of already reachable triples.
  x[0]=s.left/160.f; x[1]=s.open/16.f; x[2]=(s.types-12)*.25f; x[3]=s.slot/3.f;
  x[4]=s.hit; x[5]=s.pairs; x[6]=s.can/3.f; x[7]=s.group/3.f;
  x[8]=s.loose*.5f; x[9]=s.locked*.5f; x[10]=s.could*.25f; x[11]=s.known*.0625f;
  x[12]=s.h*.05f; x[13]=s.left<60; x[14]=s.slot>=4; x[15]=s.slot>=5;
  x[16+c]=1;
  x[19+(f>=4?3:f-1)]=1;
  x[23+(p>=3?3:p)]=1;
  x[27]=n>=3; x[28]=n>=4; x[29]=n==2; x[30]=n==1;
  x[31]=n+near>=3; x[32]=n+p>=3; x[33]=near*.5f;
  x[34]=c&&alone; x[35]=f*.33f;
  x[36]=(s.took[t]+f+p)/15.f; x[37]=((c+f+p)%3)==0;
  x[38]=((c+f+p)%3)==2; x[39]=p-near;
  const float rh=float(a.h)/float(s.h);
  x[40]=rh; x[41]=a.h*.05f; x[42]=a.h==s.h; x[43]=a.h==1;
  x[44]=a.h==s.tall[t]; x[45]=a.load/5*.2f; x[46]=a.n*.5f; x[47]=a.n==1;
  int fresh=0,shown=0,half=0,clear=0;
  for(int j=0;j<a.n;++j){
    const int b=a.blockers[j];
    if(b==1){
      ++x[48]; x[49]+=a.childH[j]*.05f;
    }else ++x[50];
    if(!a.visible[j]){
      if(b==1)++fresh;
      else ++x[51];
      continue;
    }
    int u=a.label[j],own=s.held[u],amount=own+s.free[u];
    if(u==t){
      own=c==2?0:c+1;
      if(c==2)amount-=3;
    }
    if(b==1){
      ++shown;
      x[52]+=u==t; x[53]+=own==1;
      x[54]+=own==2; x[55]+=amount==0; x[56]+=amount==1;
      x[57]+=amount==2; x[58]+=amount>=3; x[59]+=s.near[u]>=2;
      clear+=own==2;
    }else if(b==2){
      ++half;
      x[60]+=u==t; x[61]+=own==2; x[62]+=amount>=2; x[63]+=amount==1;
    }
  }
  x[64]=fresh; x[65]=shown; x[66]=half; x[67]=clear;
  x[68]=fresh+shown>0; x[69]=fresh+shown>1;
  x[70]=s.slot>=4&&n>=3; x[71]=s.slot>=4&&c==1;
  x[72]=c==1&&f>=2; x[73]=c==1&&f==1;
  x[74]=n>=3?rh:0; x[75]=n>=3?float(fresh):0;
  x[76]=n==2&&p>0; x[77]=n==1&&p==0;
  x[78]=s.slot>=5&&n>=3&&c==1;
  x[79]=s.slot>=5&&clear;
}
}
#undef SHEEP_F
