// Observable-only actor. Position, public depth from the top, and printed
// blind-stack length never encode an unseen face or height from the bottom.
#pragma once
#ifdef __CUDACC__
#define PUBLIC_FN __device__ __forceinline__
#else
#define PUBLIC_FN inline
#endif
namespace lane {
struct Surface {
  int x,y,depth,pile;
  PUBLIC_FN int pack()const{
    return x+(y<<7)+(depth<<14)+(pile<<22);
  }
  PUBLIC_FN static Surface unpack(int a){
    return {a&127,(a>>7)&127,(a>>14)&255,a>>22};
  }
  PUBLIC_FN int estimate()const{
    if(pile>0)return pile+1;
    int width=x<28?x:56-x;
    int h=(y>=52?4:width<6?7:width<11?14:24)-depth;
    return h<1?1:h;
  }
  PUBLIC_FN void encode(const Stats& q,Action& a,float* result)const{
    if(pile&&a.n<6){
      int j=a.n++;
      a.blockers[j]=1;a.visible[j]=0;a.label[j]=-1;a.childH[j]=pile;
    }
    // Only the visible children and a public stack can affect this count.
    a.load=0;
    describe(q,a,result);
    result[45]=depth*.05f;
    result[51]=pile*.1f;
    result[13]=y*.02f;
    result[14]=(x<28?x:56-x)*.04f;
    result[15]=y>=52;
    result[39]=q.took[a.type]*.08f;
    result[43]=pile==1;
    result[69]=a.n>=2;
  }
  PUBLIC_FN static void geometry(Stats& q){
    int played=0,distinct=0;
    for(int k=0;k<K;++k){
      played+=q.took[k];
      distinct+=q.took[k]+q.free[k]+q.dim[k]>0;
    }
    q.types=distinct<15?15:distinct;
    int seen=q.open+q.known;
    q.left=240-played>seen?240-played:seen;
  }
};
} // namespace lane
#undef PUBLIC_FN
