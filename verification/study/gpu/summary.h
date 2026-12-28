// Shared sufficient statistics for a compact value network. The global
// inventory is computed from visible faces and play history. No sampled type
// participates until a simulated action actually makes it visible.
#pragma once
#ifdef __CUDACC__
#define LANE_FN __device__ __forceinline__
#define LANE_ADD(i,n) atomicAdd(x+(i),int(n))
#else
#define LANE_FN inline
#define LANE_ADD(i,n) x[(i)]+=int(n)
#endif
namespace lane {
constexpr int WIDTH=192;
LANE_FN void totals(const Stats& s,int* x){
  x[0]=s.left;x[1]=s.open;x[2]=s.types;x[3]=s.slot;x[4]=s.hit;
  x[5]=s.pairs;x[6]=s.can;x[7]=s.group;x[8]=s.loose;x[9]=s.locked;
  x[10]=s.could;x[11]=s.known;x[12]=s.h;
}
LANE_FN void suit(const Stats& s,int t,int* x){
  const int c=s.held[t],f=s.free[t],p=s.dim[t],q=s.near[t],n=s.took[t]+f+p;
  LANE_ADD(13,s.took[t]);
  if(c==1&&!f&&p<2)LANE_ADD(14,1);
  if(c==2&&!f&&!p)LANE_ADD(15,1);
  const int peek=q>1?3:q?2:p?1:0;
  LANE_ADD(16+((c*5+(f>=4?4:f))*4)+peek,1);
  LANE_ADD(76+c*8+(n>=21?7:n/3),1);
}
LANE_FN void opening(const Stats& s,const Action& a,int* x){
  int t=a.type,c=s.held[t],n=c+s.free[t];
  int cls=c==2?5:c?(n>=3?4:3):n>=3?2:n==2?1:0;
  int h=a.h<=2?a.h-1:a.h<=4?2:a.h<=8?3:a.h<=14?4:5;
  LANE_ADD(100+cls*6+h,1);
  if(a.h==s.h)LANE_ADD(184,n>=3?1:0);
  if(a.n==0)LANE_ADD(185,1);
  if(a.load>=25)LANE_ADD(186,1);
  if(a.n>1)LANE_ADD(187,1);
  for(int j=0;j<a.n;++j){
    const int b=a.blockers[j];
    if(b>2)continue;
    if(!a.visible[j]){
      LANE_ADD(136+cls*4+(b==1?0:1),1);
    }else{
      int u=a.label[j],own=s.held[u],amount=own+s.free[u];
      if(u==t){own=c==2?0:c+1;if(c==2)amount-=3;}
      if(b==2){
        LANE_ADD(136+cls*4+(amount>=2?3:2),1);
        if(amount>=2)LANE_ADD(188,1);
      }else{
        LANE_ADD(160+cls*4+(own==2?3:amount>=2?2:amount==1?1:0),1);
        if(u==t)LANE_ADD(189,1);
        if(own==1)LANE_ADD(190,1);
        if(own==2)LANE_ADD(191,1);
      }
    }
  }
}
} // namespace lane
#undef LANE_FN
#undef LANE_ADD
