// Only a previously known label can affect the per-suit histograms.
#pragma once
#ifdef __CUDACC__
#define FACE_FN __device__ __forceinline__
#define FACE_ADD(x,v) atomicAdd(&(x),int(v))
#else
#define FACE_FN inline
#define FACE_ADD(x,v) (x)+=int(v)
#endif
namespace face {
constexpr int T=20,F=64;
struct Point {int x,y,h,t;};
struct Hist {
  int n,z,z2,above,below,top,bottom;
  int bin[15],close[6],axis[8],half[8];
};
FACE_FN int magnitude(int x){return x<0?-x:x;}
FACE_FN int least(int x,int y){return x<y?x:y;}
FACE_FN void observe(Hist& q,int dx,int dy,int h,int dh){
  const int d=magnitude(dh),r=dx*dx+dy*dy;
  FACE_ADD(q.n,1);FACE_ADD(q.z,h);FACE_ADD(q.z2,h*h);
  if(dh>0)FACE_ADD(q.above,1);
  if(dh<0)FACE_ADD(q.below,1);
  if(dh>3)FACE_ADD(q.top,1);
  if(dh<-3)FACE_ADD(q.bottom,1);
  FACE_ADD(q.bin[7+(dh<0?-1:1)*least(7,d)],1);
  if(r<=128)FACE_ADD(q.close[0],1);
  if(r<=512)FACE_ADD(q.close[1],1);
  if(r<=128&&d<=3)FACE_ADD(q.close[2],1);
  if(r<=512&&d<=3)FACE_ADD(q.close[3],1);
  if(r<=256&&d<=1)FACE_ADD(q.close[4],1);
  if(r<64)FACE_ADD(q.close[5],1);
  const int angles[8]={dx,-dx,dy,-dy,dx+dy,dx-dy,dy-dx,-dx-dy};
  for(int j=0;j<8;j++){
    const int a=magnitude(8*dh+angles[j]);
    if(a<=12)FACE_ADD(q.axis[j],1);
    if(a<=24)FACE_ADD(q.half[j],1);
  }
}
struct Summary {
  int visible,distinct,one,two,squared,paired,same,blocs;
};
FACE_FN void census(Summary& s,const Hist& q){
  if(!q.n)return;
  FACE_ADD(s.visible,q.n);FACE_ADD(s.distinct,1);
  FACE_ADD(s.one,q.n%3==1);FACE_ADD(s.two,q.n%3==2);
  FACE_ADD(s.squared,q.n*q.n);FACE_ADD(s.paired,q.bin[7]%3!=0);
  FACE_ADD(s.same,q.bin[7]);FACE_ADD(s.blocs,q.bin[7]>=3);
}
FACE_FN void features(const Point& p,int kinds,const Hist& all,const Hist& a,const Summary& s,float* x){
  float inv=a.n?1.f/float(a.n):1.f;
  float mean=a.z*inv;
  const int avg=all.n/(kinds*3);
  x[0]=a.n/15.f;
  x[1]=float(a.n==0);
  x[2]=float(a.n%3==1);
  x[3]=float(a.n%3==2);
  x[4]=(a.n-s.visible/float(kinds))*.25f;
  x[5]=(avg*3-a.n)*.2f;
  x[6]=a.n>=avg*3;
  x[7]=a.n>avg*3;
  x[8]=a.n>=avg*3+3;
  x[9]=a.above*.1f;
  x[10]=a.below*.1f;
  x[11]=a.top*.1f;
  x[12]=a.bottom*.1f;
  x[13]=(mean-p.h)*.1f;
  x[14]=(a.z2*inv-mean*mean)*.02f;
  for(int j=0;j<15;j++)x[15+j]=a.bin[j]*(j==0||j==14?.1f:.5f);
  for(int j=0;j<6;j++)x[30+j]=a.close[j]*.33f;
  for(int j=0;j<8;j++){x[36+j]=a.axis[j]*.33f;x[44+j]=a.half[j]*.2f;}
  x[52]=s.visible/float(all.n);
  x[53]=s.distinct/float(kinds);
  x[54]=s.one/float(kinds);
  x[55]=s.two/float(kinds);
  x[56]=p.h*.05f;
  x[57]=all.above/float(all.n);
  x[58]=all.bin[7]*.06f;
  x[59]=(s.squared/float(s.visible?s.visible:1)-s.visible/float(kinds))*.25f;
  x[60]=s.paired*.25f;
  x[61]=s.same*.1f;
  x[62]=s.blocs*.25f;
  x[63]=(all.n/3.f-avg*kinds)/kinds;
}
} // namespace face
#undef FACE_ADD
#undef FACE_FN
