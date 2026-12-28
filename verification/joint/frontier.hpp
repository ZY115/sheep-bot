// Public geometric frontier, shared by the trainer and the search.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace joint {
using Mask=uint64_t;
constexpr int K=24, D=128, Move=1, Undo=2, Mix=4, Life=8;
constexpr int M=-101,U=-102,S=-103,R=1000;
inline Mask bit(int i){return Mask(1)<<i;}
inline int pop(Mask& m){int i=std::countr_zero(m);m&=m-1;return i;}
inline int size(Mask m){return std::popcount(m);}

struct State {
    Mask live=0;
    int stock=0,n=0,past=0,last=-1,held=-1;
    bool mixed=false;
    int8_t face[64]{},tray[8]{},spare[K]{},buried[3]{-1,-1,-1},cover[3]{-1,-1,-1};
    int8_t cnt[K]{};
    int landed=0;
    int table(int k)const{
        int a=spare[k];
        for(int x:cover)a+=x==k;
        return a;
    }
    bool push(int t){
        if(cnt[t]==2){
            int j=0;
            for(int i=0;i<n;++i)if(tray[i]!=t)tray[j++]=tray[i];
            cnt[t]=0;n=j;++landed;return true;
        }
        int at=n;
        if(cnt[t])for(int i=0;i<n;++i)if(tray[i]==t)at=i+1;
        for(int i=n;i>at;--i)tray[i]=tray[i-1];
        tray[at]=t;++n;++cnt[t];return false;
    }
    void strip(bool life){
        if(life){
            int i=0;
            for(int k=0;k<K;++k)while(spare[k]&&i<3){buried[i++]=k;--spare[k];}
        }
        for(int i=0;i<3;++i){
            int t=tray[i];--cnt[t];
            if(life)cover[i]=t;else ++spare[t];
        }
        n-=3;
        for(int i=0;i<n;++i)tray[i]=tray[i+3];
        last=held=-1;stock&=~(life?Life:Move);
    }
};

struct Spot {int x=0,y=0,z=0,pile=0; bool lit=false;};
struct Graph {
    int count=0,kinds=0;
    int cleared[K]{};
    Mask above[64]{},under[64]{},never=0,main=0;
    Spot pos[64];
    bool overlap(int i,int j)const{
        return std::abs(pos[i].x-pos[j].x)<8&&std::abs(pos[i].y-pos[j].y)<8;
    }
    bool load(const int16_t* a,int len,State& s){
        if(len<10)return false;
        count=a[0];kinds=a[1];s.past=a[2];s.n=a[3];s.stock=a[4];s.mixed=a[5];s.held=a[6];
        if(count<0||count>60||kinds<1||kinds>K||s.n<0||s.n>6||len!=10+s.n+2*kinds+6*count||
           s.held < -1||s.held>=count||s.stock<0||s.stock>15)return false;
        int cursor=10;
        for(int i=0;i<s.n;++i){
            int t=a[cursor++];
            if(t<0||t>=kinds||++s.cnt[t]>2)return false;
            s.tray[i]=t;
        }
        for(int k=0;k<kinds;++k)cleared[k]=a[cursor++];
        for(int k=0;k<kinds;++k){
            int x=a[cursor++];if(x<0||x>6)return false;
            s.spare[k]=x;
        }
        for(int i=0;i<count;i++){
            const auto* p=a+cursor;cursor+=6;
            pos[i]={p[0],p[1],p[2],p[4],p[5]!=0};
            if(p[3]<0||p[3]>=kinds)return false;
            s.face[i]=p[3];s.live|=bit(i);
            if(p[0]<1000)main|=bit(i);
        }
        for(int i=0;i<count;i++)if(!pos[i].lit){
            for(int j=0;j<count;j++)if(pos[j].z>pos[i].z&&overlap(i,j))link(j,i);
            if(!above[i])never|=bit(i);
        }
        if(a[7]>=0&&a[7]<kinds&&s.cnt[a[7]]&&a[8]<1000){
            int i=count++;
            s.last=i;pos[i]={a[8],a[9],3001,0,true};s.face[i]=a[7];main|=bit(i);
            for(int j=0;j<i;j++)if(overlap(i,j))link(i,j);
        }
        return true;
    }
    void link(int upper,int lower){
        above[lower]|=bit(upper);under[upper]|=bit(lower);
    }
    Mask bright(const State& s)const{
        Mask free=0;
        for(Mask m=s.live&~never;m;){
            int i=pop(m);if(!(above[i]&s.live))free|=bit(i);
        }
        return free;
    }
    int color(const State& s,int act)const{
        return act>=64?s.cover[act-64]:act>=0?s.face[act]:-act-1;
    }
    // The caller supplies an explicit chance outcome for a shuffle.
    void advance(State& s,int act)const{
        if(act==M){s.strip(false);return;}
        if(act==S){s.stock&=~Mix;s.mixed=true;s.held=-1;return;}
        if(act==U){
            s.stock&=~Undo;
            int t=s.face[s.last],p=s.n-1;
            while(s.tray[p]!=t)--p;
            --s.n;--s.cnt[t];--s.past;
            for(int i=p;i<s.n;++i)s.tray[i]=s.tray[i+1];
            s.live|=bit(s.last);s.held=s.last;s.last=-1;
            return;
        }
        bool life=act>=R;if(life)act-=R;
        int t=color(s,act);
        s.held=s.last=-1;
        if(act<0)--s.spare[t];
        else if(act>=64){
            int i=act-64;s.cover[i]=s.buried[i];s.buried[i]=-1;
        }else{
            s.live^=bit(act);
            if(main&bit(act)){++s.past;s.last=act;}
        }
        if(s.push(t))s.last=-1;
        if(life)s.strip(true);
    }

    void features(const State& s,float* f)const{
        std::fill_n(f,D,0.f);
        int lit[K]{},near[K]{},dim[K]{},all[K]{},side[K]{};
        int reaches[K]{};
        int open=0,visible=0,loose=0,stacks=0,big=0;
        for(Mask m=s.live;m;){
            int i=pop(m),t=s.face[i];++all[t];
            auto blocked=above[i]&s.live;
            if(!blocked&&!(never&bit(i))){
                ++lit[t];++open;stacks+=std::max(0,pos[i].pile);
                big+=pos[i].pile>0;
                if(!(bit(i)&main))++side[t];
            }else{
                ++dim[t];++visible;
                if(size(blocked)==1&&!(never&bit(i))){
                    ++near[t];++reaches[int(s.face[std::countr_zero(blocked)])];
                }
            }
        }
        for(int i=0;i<3;++i)if(s.buried[i]>=0){
            int t=s.buried[i];++dim[t];++near[t];++all[t];++visible;
        }
        int lower=0;
        for(int t=0;t<kinds;++t){
            int x=s.table(t);lit[t]+=x;side[t]+=x;open+=x;all[t]+=x;loose+=side[t];
            int a=s.cnt[t],b=lit[t],c=near[t],d=dim[t],h=all[t];
            lower+=(3-(h+a)%3)%3;
            // Counts are invariant under a permutation of the tile labels.
            ++f[(a*4+std::min(3,b))*3+std::min(2,c)];
            ++f[36+a*5+std::min(4,h)];
            if(b)++f[51+std::min(5,a+b)];
            if(d)++f[57+std::min(5,a+h)];
            if(side[t])++f[63+std::min(5,a+h)];
            if(a&&a+b>=3){++f[69];f[70]+=a;}
            if(a&&a+b+c>=3)f[71]+=a;
            if(a&&a+h<3)f[72]+=a;
            if(a&&!b)f[73]+=a;
            f[74]+=(a+b)/3;f[75]+=(a+h)/3;f[76]+=(a+b+c)/3;
            f[77]+=reaches[t]*(a+b>=3);f[78]+=c;
            if(3-a<=7-s.n&&a+b>=3)++f[79];
            if(a==2)++f[80];
            if(a&&b&&s.n<6)++f[81];
            if(h+a>0)++f[82];
            if(a+b>=3)f[83]+=std::max(0,b-side[t]);
            if(a&&c&&a+b<3)++f[84];
            f[85]+=!!b;f[86]+=!!h;
            if(a+h>0)++f[87+std::min(6,cleared[t]/3)];
        }
        f[94]=open;f[95]=visible;f[96]=loose;f[97]=big;f[98]=stacks*.25f;
        f[99]=s.past*.05f;f[100]=kinds-15;f[101]=s.n;f[102]=lower*.25f;
        f[103]=s.last>=0;f[104]=s.held>=0;f[105]=s.mixed;
        for(int i=0;i<4;i++)f[106+i]=!!(s.stock&(1<<i));
        f[110+s.n]=1;
        f[117]=s.n-f[70];f[118]=s.n-f[71];f[119]=s.n-f[72];
        f[120]=open+visible;f[121]=open+visible+lower;
        f[122]=s.n==6&&!f[79];f[123]=bool(f[79]);
        f[124]=std::max(0,240-s.past-open-visible)*.02f;
        for(int j=0;j<std::min(s.n,3);j++){
            int t=s.tray[j];f[125]+=s.cnt[t]==2;f[126]+=lit[t]>0;f[127]+=s.cnt[t]+all[t]>=3;
        }
    }
};
} // namespace joint
