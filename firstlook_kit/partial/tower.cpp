// Coordinates and observed occlusion only. There is no face, raw layer or deal argument.
// A batch holds the current observation. The first n entries are bright board positions.
#include <algorithm>
#include <cstdint>
#include <cmath>
using std::abs;
using std::max;
using std::min;
constexpr int F=96;
struct Point { int x,y,group,pile; };
inline int ring(int d) {
    return d==0?0:d<=4?1:d<8?2:d<12?3:d<16?4:d<24?5:d<32?6:7;
}
extern "C" __declspec(dllexport) int observe_depth(int m,int n,const Point* points,uint8_t* buffer) {
    if(n<0||n>128||m<n||m>2048)return -1;
    int common[8]{};
    bool aligned=true;
    int px=-1,py=-1;
    int cover[2048]{};
    for(int j=0;j<m;j++){
        const auto& t=points[j];
        if(t.group<0||t.group>3||t.pile<0||t.pile>64||(t.group==0)!=(j<n))return -1;
        ++common[t.group];
        if(t.pile){common[4]++;common[5]+=t.pile;}
        if(t.group<=1&&!t.pile){
            int a=(t.x%4+4)%4,b=(t.y%4+4)%4;
            if(px>=0&&(px!=a||py!=b))aligned=false;
            px=a;py=b;
        }
        if(t.group==1) for(int l=0;l<n;l++)
            cover[j]+=abs(t.x-points[l].x)<8 && abs(t.y-points[l].y)<8;
    }
    common[6]=aligned;
    for(int i=0;i<n;i++){
        int v[F]{};
        for(int j=0;j<7;j++)v[j]=common[j];
        const auto& root=points[i];
        v[7]=root.pile;
        int side[4][4]{};
        int mist=0;
        for(int j=0;j<m;j++)if(i!=j){
            const auto& t=points[j];
            int x=t.x-root.x,y=t.y-root.y,g=t.group;
            int u=abs(x),w=abs(y),d=max(u,w),l=min(u,w);
            int r=ring(d);
            ++v[8+8*g+r];
            if(l<=2)++v[40+4*g+min(3,d/8)];
            if(d<=12){
                if(x>=abs(y))++side[g][0];
                if(x<=-abs(y))++side[g][1];
                if(y>=abs(x))++side[g][2];
                if(y<=-abs(x))++side[g][3];
            }
            if(g==1&&d<8) {
                v[72]+=(8-d)*(8-l);
                ++v[73+(cover[j]>1)];
                v[75]+=cover[j];
            }
            if(g==2&&u<=6&&w<=6&&u%4==2&&w%4==2)
                mist|=1<<((x+6)/4+(y+6));
            if(g==3 && d<=12){
                if(d<8)v[76]+=(8-d)*(8-l);
                if(d<8)++v[77];
                if(d<=4)++v[78];
                if(d<=8&&l<=4)++v[79];
            }
            if(g==0&&d<=16){
                v[80]+=t.pile;
                ++v[81+int(d==8)];
            }
            if(g<=1&&d<=16)++v[83+int(d%4!=0||l%4!=0)];
        }
        for(int g=0;g<4;g++){
            std::sort(side[g],side[g]+4);
            for(int j=0;j<4;j++)v[56+g*4+j]=side[g][j];
        }
        // Four adjacent half-tile edges and the four neighboring corners.
        for(int edge:{0x0006,0x6000,0x0110,0x0880})v[85]+=(mist&edge)==edge;
        for(int edge:{0x0013,0x008c,0x3100,0xc800})v[86]+=(mist&edge)==edge;
        v[87]=v[72]/16;
        v[88]=v[76]/16;
        v[89]=v[74]+v[73];
        v[90]=v[30]+v[29]+v[28]+v[27]+v[26]+v[25]+v[24];
        for(int g=0;g<4;g++){
            for(int j=0;j<4;j++)v[91+g]+=v[8+g*8+j];
        }
        v[95]=v[91]+v[92]+v[93];
        for(int j=0;j<F;j++)buffer[i*F+j]=uint8_t(min(255,v[j]));
    }
    return F;
}

template<int A,int B> static const float* dense(const float* p,const float* in,float* out,bool act=true){
    for(int i=0;i<B;i++){
        const float* w=p+i*A;
        float sum[8]{};
        for(int k=0;k<A;k+=8)for(int j=0;j<8;j++)sum[j]+=in[k+j]*w[k+j];
        float v=p[A*B+i];
        for(float s:sum)v+=s;
        out[i]=act?max(v,0.f):v;
    }
    return p+B*(A+1);
}
extern "C" __declspec(dllexport) int depth_fit(int n,const uint8_t* data,int size,const float* weights,float* out){
    if(n<1||n>128||size!=192+97*64+65*48+49*16+17*4)return -1;
    for(int i=0;i<n;i++){
        float x[96],a[64],b[48],c[16];
        for(int j=0;j<F;j++)
            x[j]=(std::log1p(float(data[i*F+j]))-weights[j])*weights[F+j];
        auto p=dense<96,64>(weights+192,x,a);
        p=dense<64,48>(p,a,b);
        p=dense<48,16>(p,b,c);
        p=dense<16,4>(p,c,out+i*4,false);
        if(p-weights!=size)return -1;
    }
    return 0;
}
