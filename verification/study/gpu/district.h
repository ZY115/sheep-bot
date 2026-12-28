// A local estimate of where the public shortfalls are concentrated. At no
// point is a candidate's unknown child position, height, kind or existence
// an argument. Neighbours include picked faces, but never count one twice.
#pragma once
#ifdef __CUDACC__
#define REGION_FN __device__ __forceinline__
#else
#define REGION_FN inline
#endif
namespace lane {
struct District {
  static constexpr int Width=32;
  struct Counts {
    int total,same,need,pair,single,loose,dim,shortfall;
    REGION_FN void add(int w,bool match,int debt,int c,int f,int dark){
      total+=w;
      same+=w*match;
      need+=w*debt;
      pair+=w*(c==2&&f==0);
      single+=w*(c==1&&f<2);
      loose+=w*(c==0&&f==2);
      dim+=w*(c+f<3&&c+f+dark>=3);
      shortfall+=w*(c>0&&c+f+dark<3);
    }
    REGION_FN void finish(float* x)const{
      float gain=4.f/(total+6);
      x[0]=total*(1.f/96.f);
      x[1]=same*gain;
      x[2]=need*gain*.25f;
      x[3]=pair*gain;
      x[4]=single*gain;
      x[5]=loose*gain;
      x[6]=dim*gain;
      x[7]=shortfall*gain;
    }
  };
  Counts floor,near,corner;
  REGION_FN static int distance(int z){return z<0?-z:z;}
  REGION_FN static int missing(int seen){return (3-seen%3)%3;}
  REGION_FN void put(const Stats& q,int pick,int t,int dx,int dy,int heightGap,int depthGap){
    const bool match=pick==t;
    const int c=(q.held[t]+match)%3,f=q.free[t]-match,d=q.dim[t];
    const int debt=missing(q.took[t]+q.free[t]+d);
    int h=distance(heightGap+1),z=distance(depthGap-1),r=dx*dx+dy*dy;
    // The tile below this one is only a query point. One scale uses
    // estimated remaining height, the other uses public top-down depth.
    floor.add((h<=4)+(h<=2)+2*(h==0),match,debt,c,f,d);
    near.add((r<=576)+(r<=196)+2*(r<64),match,debt,c,f,d);
    corner.add((r<=576&&h<=3)+(r<=256&&h<=2)+2*(r<=144&&z<=1),match,debt,c,f,d);
  }
  REGION_FN void describe(const Stats& q,int t,float* x)const{
    floor.finish(x);near.finish(x+8);corner.finish(x+16);
    const int seen=q.took[t]+q.free[t]+q.dim[t],debt=missing(seen);
    const int c=(q.held[t]+1)%3,f=q.free[t]-1;
    x[24]=debt==1;x[25]=debt==2;
    x[26]=c==2&&!f&&!q.dim[t];
    x[27]=c==1&&f+q.dim[t]<2;
    int unseen=0,pairs=0,ones=0,debtHeld=0;
    for(int i=0;i<K;++i){
      int d=missing(q.took[i]+q.free[i]+q.dim[i]);
      int count=(q.held[i]+(i==t))%3;
      unseen+=d;
      bool stuck=count>0&&count+q.free[i]-(i==t)+q.dim[i]<3;
      if(stuck){
        pairs+=count==2;
        ones+=count==1;
        debtHeld+=d;
      }
    }
    x[28]=unseen*.05f;x[29]=pairs*.5f;x[30]=ones*.25f;x[31]=debtHeld*.125f;
  }
};
} // namespace lane
#undef REGION_FN
