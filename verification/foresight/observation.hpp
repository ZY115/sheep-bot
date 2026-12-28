// The actor sees no physical identifiers, raw heights, deck sizes, random
// streams, sampling labels, hidden colors, teacher moves or future outcomes.
#pragma once
#ifdef __CUDACC_RTC__
#define ACT __device__ __forceinline__
#else
#define ACT inline
#endif

namespace actor {
constexpr int K=24,Capacity=128,Actions=64,C=64,F=128;
using Scalar=signed char;
constexpr int M=-101,U=-102,S=-103,R=1000,Stop=-999;
ACT int hi(int a,int b){return a>b?a:b;}
ACT int lo(int a,int b){return a<b?a:b;}
ACT int gap(int a,int b){return a>b?a-b:b-a;}
ACT int yes(int x){return int(x>0);}
struct Token {
    int x,y,t,pile,open,side,held,hiddenAbove,played,nearby,coverage,alone;
    ACT bool overlaps(const Token& r)const{
        return gap(x,r.x)<8&&gap(y,r.y)<8;
    }
};
struct Type {
    int held,lit,dim,near,pile,side,removed,blocked,prior,high,top,soft;
    ACT int instant()const{return held+lit;}
    ACT int seen()const{return held+lit+dim;}
};
struct Visible {
    int count,kinds,n,past,stock,mixed,last,lx,ly;
    int tray[6],cleared[K];
    Token u[Capacity];
    Type color[K];
    int pairs,hits,ready,loose,locked,blind,shown,bottom,shelf,peak,contact,minLater,largest;
    ACT void project(int i){
        Token& t=u[i];
        t.coverage=0;t.alone=-1;
        if(!t.open)for(int j=0;j<count;j++)if(u[j].open&&u[j].overlaps(t)){
            t.alone=j;++t.coverage;
        }
        if(t.hiddenAbove||t.coverage!=1)t.alone=-1;
    }
    ACT void suit(int k){
        Type q{};
        q.removed=cleared[k];
        for(int i=0;i<n;i++)q.held+=tray[i]==k;
        for(int i=0;i<count;i++)if(u[i].t==k){
            auto t=u[i];
            if(t.open){
                ++q.lit;
                q.side+=t.side;q.pile+=t.pile>0;
                q.high=hi(q.high,t.played);
                q.top=hi(q.top,t.pile);
                q.soft+=t.nearby>0;
            }else{
                ++q.dim;q.near+=t.alone>=0;
                q.blocked+=t.hiddenAbove;
            }
        }
        q.prior=(3-q.seen()%3)%3;
        color[k]=q;
    }
    ACT void summary(){
        pairs=hits=ready=loose=locked=blind=shown=bottom=shelf=peak=contact=minLater=largest=0;
        for(int t=0;t<K;t++){
            auto q=color[t];
            pairs+=q.held==2;hits+=q.held==2&&q.lit>0;
            ready+=q.instant()>=3&&(3-q.held<=7-n);
            loose+=q.instant()<3?q.held:0;
            locked+=q.seen()<3?q.held:0;
            blind+=q.pile;shown+=q.lit;bottom+=q.dim;shelf+=q.side;
            peak=hi(peak,q.high);contact+=q.near;minLater+=q.prior;largest=hi(largest,q.top);
        }
    }
    ACT bool revive()const{
        return n==6&&!hits&&(stock&8)&&!(stock&5)&&(!(stock&2)||last<0);
    }
    ACT int option(int i)const{
        auto t=u[i];
        if(!t.open||t.held)return Stop;
        if(n<6||color[t.t].held==2)return i;
        if(revive()&&!t.side)return R+i;
        return Stop;
    }
    ACT bool can(int item)const{
        if(n<3||(n==6&&hits))return false;
        if(item==M)return stock&1;
        if(item==U)return (stock&2)&&last>=0;
        if(item==S)return stock&4;
        return false;
    }
    ACT void context(Scalar* z)const{
        for(int j=0;j<C;j++)z[j]=0;
        z[0]=n;z[1]=pairs;z[2]=hits;z[3]=ready;z[4]=loose;z[5]=locked;
        z[6]=blind;z[7]=shown;z[8]=bottom;z[9]=shelf;z[10]=peak;z[11]=contact;
        z[12]=minLater;z[13]=largest;z[14]=kinds;z[15]=mixed;
        for(int i=0;i<4;i++)z[16+i]=(stock>>i)&1;
        z[20]=past/3;z[21]=last>=0;z[22]=past>=48;z[23]=past>=144;
        z[24]=lo(127,(past+count)/3);z[25]=n>=5;z[26]=n>=5&&!ready;
        z[27]=n>=4&&!hits;z[28]=n==6&&!hits;z[29]=!pairs;z[30]=!ready;z[31]=revive();
        for(int i=0;i<n;i++){
            auto q=color[tray[i]];
            z[32+4*i]=q.held;z[33+4*i]=q.lit;z[34+4*i]=q.dim;
            z[35+4*i]=q.removed/3;
        }
        for(int j=0;j<K;j++){
            auto q=color[j];
            z[56]+=q.seen()>=3;
            z[57]+=q.instant()+q.near>=3;
            z[58]+=q.held>0&&!q.lit;
            z[59]+=q.held==2&&q.lit==0;
            z[60]+=q.pile>0&&q.instant()>=3;
            z[61]+=q.removed==0&&q.seen()>0;
            z[62]+=q.removed>=15;
            z[63]+=q.seen()+q.removed>=18;
        }
    }
    ACT void describe(int code,Scalar* z)const{
        for(int j=0;j<F;j++)z[j]=0;
        bool life=code>=R;
        bool card=code>=0;
        z[0]=card&&!life;z[1]=code==M;z[2]=code==U;z[3]=code==S;z[4]=life;
        int at=life?code-R:code;
        int k=card?u[at].t:code==U?last:-1;
        int delta=card?(color[k].held==2?-2:1):code==M?-3:code==U?-1:0;
        int next=n+delta-3*life;
        z[5]=next;z[6]=next==6;z[7]=delta==-2;z[8]=next>=5;
        if(k>=0){
            const Type& q=color[k];
            int total=q.seen()+q.removed,b=q.instant(),m=q.held;
            z[9]=m;z[10]=q.lit;z[11]=q.dim;z[12]=q.near;z[13]=q.pile;z[14]=q.side;
            z[15]=q.removed/3;z[16]=q.blocked;z[17]=q.prior;z[18]=q.high;z[19]=q.top;
            z[20]=q.soft;z[21]=b;z[22]=q.seen();z[23]=total;
            z[24]=hi(0,15-total);z[25]=hi(0,18-total);z[26]=total>=15;
            z[27]=b==1;z[28]=b==2;z[29]=b==3;z[30]=b>=4;z[31]=b+q.near>=3;
            z[32]=q.seen()>=3;z[33]=!m;z[34]=m==1;z[35]=m==2;
            z[36]=card&&m==0&&hits;z[37]=card&&m<2&&hits;
            z[38]=card&&m==1&&!hits;z[39]=k==last;z[40]=n==5&&m==0&&!pairs;
            for(int i=0;i<n;i++)if(tray[i]==k){z[41]=i+1;z[42]+=i<3;}
            z[43]=card?pairs+(m==1)-(m==2):pairs-(m==2);
            z[44]=m==1&&q.lit==1;z[45]=b>=3&&m<2;z[46]=q.lit==1;z[47]=q.seen()==2;
        }
        if(card){
            auto a=u[at];
            z[48]=a.side;z[49]=a.pile>0;z[50]=hi(0,a.pile);z[51]=a.pile<0;
            z[52]=a.played;z[53]=a.nearby;z[54]=a.played==color[k].high;
            z[55]=a.played==peak;z[56]=peak-a.played;z[57]=a.played>4;
            if(!a.side){
                z[58]=gap(28,a.x);z[59]=a.y;z[60]=a.y>=52;
                z[61]=a.x<=8||a.x>=48;z[62]=a.y>=56&&gap(28,a.x)<=6;
                z[63]=last>=0&&gap(a.x,lx)<8&&gap(a.y,ly)<8;
            }
            for(int j=0;j<count;j++)if(j!=at){
                const auto& b=u[j];
                if(a.side!=b.side)continue;
                bool close=gap(a.x,b.x)<16&&gap(a.y,b.y)<16;
                if(close&&!a.side){
                    ++z[64];z[65]+=b.open;z[66]+=b.t==k;z[67]+=b.pile>0;
                }
                if(b.open||!a.overlaps(b))continue;
                int m=b.t,c=color[m].held,open=color[m].lit;
                if(k==m){c=(c+1)%3;--open;}
                int have=c+open;
                ++z[68];z[69]+=k==m;z[70]+=b.hiddenAbove;
                if(b.alone==at){
                    ++z[71];z[72]+=m==k;
                    z[73]+=c==0;z[74]+=c==1;z[75]+=c==2;
                    z[76]+=have==0;z[77]+=have==1;z[78]+=have==2;z[79]+=have>=3;
                    z[80]+=c==2&&m==k;z[81]+=c==2&&!open;
                    z[82]+=c==2&&open;z[83]+=have==2&&next<=4+c;
                    z[84]+=color[m].seen()>=3;z[85]+=color[m].near>1;
                    z[86]+=color[m].pile>0;z[87]+=color[m].side>0;
                }else if(b.coverage==2&&!b.hiddenAbove){
                    ++z[88];z[89]+=k==m;z[90]+=c==2;z[91]+=have==2;
                    z[92]+=have>=3;z[93]+=c>=1;
                }else{
                    ++z[94];z[95]+=c==2;
                }
            }
            z[96]=z[71]>0;z[97]=z[71]>1;z[98]=z[75]>0;
            z[99]=z[71]==0&&a.pile<=0;z[100]=z[71]==0&&z[88]>0;
            z[101]=a.pile>0&&next<=5;z[102]=a.pile>0&&color[k].held>0;
            z[103]=a.pile>0&&color[k].instant()>=3;
            z[104]=a.pile>0&&ready==0;z[105]=a.pile>0&&hits>0;
            z[106]=next==6&&z[75]==0;z[107]=next==6&&z[43]==0;
            z[108]=z[75]>0&&color[k].held==2;z[109]=delta==-2&&!z[71];
            z[110]=z[78]>0&&delta==-2;z[111]=a.side&&delta==-2;
        }
        if(code==S||code==U||code==M||life){
            for(int i=0;i<n;i++){
                auto q=color[tray[i]];
                z[(i<3?112:116)+(q.held==2?2:0)+int(q.lit>0)]++;
                z[120+int(i>=3)]+=q.instant()>=3;
                z[122+int(i>=3)]+=q.seen()<3;
                z[124+int(i>=3)]+=q.prior;
            }
            if(last>=0){
                for(int j=0;j<count;j++){
                    auto t=u[j];
                    if(!t.side&&t.open&&gap(t.x,lx)<8&&gap(t.y,ly)<8){
                        ++z[126];z[127]+=color[t.t].held>0;
                    }
                }
            }
        }
    }
};
} // namespace actor
