// Conditional mobility after every candidate. All computations here are on
// the public observation. In particular, a dim card with one known blocker
// may still be blocked by an *unknown* card, so we keep both estimates.
#pragma once
namespace prospect {
using namespace actor;
constexpr int Width=F+128;

ACT void describe(const Visible& q,int code,Scalar* dst){
    q.describe(code,dst);
    Scalar* z=dst+F;
    for(int i=0;i<128;i++)z[i]=0;
    const bool card=code>=0,life=code>=R,move=code==M,undo=code==U,wash=code==S;
    const int at=life?code-R:code;
    const int face=card?q.u[at].t:undo?q.last:-1;
    const int copies=face>=0?q.color[face].held:0;
    const int next=dst[5],room=7-next;
    int first[3]={-1,-1,-1};
    if(move||life){
        int pos=q.n;
        if(life)for(int j=0;j<q.n;j++)if(q.tray[j]==face)pos=j+1;
        for(int j=0;j<3;j++)first[j]=life&&j==pos?face:q.tray[j-int(life&&j>pos)];
    }
    int nearby[K]{},unlocked[K]{};
    if(card||undo){
        const int x=card?q.u[at].x:q.lx;
        const int y=card?q.u[at].y:q.ly;
        int groups=0;
        for(int j=0;j<q.count;j++){
            if(j==at)continue;
            const auto& t=q.u[j];
            if(t.side!=(card&&q.u[at].side))continue;
            if(t.side&&undo)continue;
            int dx=gap(t.x,x),dy=gap(t.y,y);
            bool touch=dx<8&&dy<8;
            if(touch&&undo&&t.open){--unlocked[t.t];++z[96];}
            if(touch&&card&&!t.open){
                if(t.alone==at){
                    ++unlocked[t.t];
                    if(q.color[t.t].instant()>=2)++z[97];
                }
                if(t.coverage==2&&!t.hiddenAbove)++z[98];
                if(t.coverage>=3)++z[99];
                if(t.hiddenAbove)++z[100];
                z[101]+=dx+dy<=5;
                z[102]+=q.color[t.t].seen()>=3;
                z[103]+=q.color[t.t].held>0;
            }
            if(t.side)continue;
            if(dx<14&&dy<14){
                ++nearby[t.t];
                if(q.color[t.t].instant()>=3)++z[104];
                if(q.color[t.t].held>0)++z[105];
                if(q.color[t.t].seen()<3)++z[106];
                if(t.t==face&&!t.open)++z[107];
                if(t.open)groups|=1<<t.t;
                z[108]+=t.played>=3;
                z[109]+=t.pile>0;
            }else if(dx<21&&dy<21){
                ++z[110];z[111]+=t.t==face;
                z[112]+=q.color[t.t].held>0;
                z[113]+=q.color[t.t].instant()>=3;
            }
        }
        while(groups){++z[114];groups&=groups-1;}
        if(card&&!q.u[at].side){
            z[115]=q.u[at].played+1==q.peak;
            z[116]=q.u[at].pile>0&&q.u[at].pile==q.largest;
            z[117]=q.u[at].played>1&&q.u[at].pile<=0;
            z[118]=q.u[at].pile==1;
            z[119]=q.u[at].nearby-q.u[at].played;
            z[120]=q.u[at].x%8;
            z[121]=q.u[at].y%8;
            z[122]=q.u[at].y>=46&&gap(q.u[at].x,28)>14;
            z[123]=q.u[at].pile>0&&q.u[at].y<45;
        }
    }
    int pairs=0,ready=0,soft=0,hit=0,potential=0,known=0;
    int direct=0,risk=0,highest=0;
    for(int k=0;k<K;k++){
        const auto& u=q.color[k];
        int pushed=card&&k==face,removed=undo&&k==face;
        int side=(first[0]==k)+(first[1]==k)+(first[2]==k);
        int held=(u.held+pushed)%3-removed-side;
        int open=u.lit-pushed+side;
        // Replaying the returned card immediately is forbidden. Upper
        // estimates allow it only as a later member of a group.
        int certain=wash?u.side:open+lo(0,unlocked[k])-int(life)*u.side;
        int seen=wash?u.side:open+unlocked[k];
        int need=3-held;
        bool allow=room>=need;
        bool guaranteed=certain>=need&&allow;
        bool reachable=seen>=need&&allow;
        int total=u.seen()+u.removed;
        int after=u.seen()-3*int(pushed&&copies==2);
        int pending=(3-after%3)%3;
        int guess=hi(pending,hi(0,15-total));
        bool owed=held>0;
        bool doublet=held==2;
        bool free=seen>0;
        int inPile=u.pile-int(pushed&&q.u[at].pile>0);
        int delta=need-seen;
        if(!u.seen()&&!u.removed)continue;
        pairs+=doublet;
        ready+=guaranteed;
        soft+=reachable;
        hit+=doublet&&free;
        known+=after>=3;
        potential+=allow&&delta==1;
        direct+=guaranteed&&doublet;
        risk+=held*int(after<3);
        highest=hi(highest,reachable?held+1:0);
        z[0+held]+=guaranteed;
        z[3+held]+=reachable;
        z[6+held]+=free;
        z[9+held]+=delta==1;
        z[12+held]+=delta>=2;
        z[15+held]+=allow&&after>=3&&!reachable;
        z[18+held]+=allow&&after>=3&&!reachable&&u.near>0;
        z[21+held]+=allow&&after==2;
        z[24+held]+=allow&&after>=3&&inPile>0;
        z[27+held]+=allow&&after>=3&&u.side+side>0;
        z[30+held]+=allow&&delta==1&&inPile>0;
        z[33+held]+=allow&&delta==1&&u.side+side>0;
        z[36+held]+=allow&&delta==1&&nearby[k]>0;
        z[39+held]+=allow&&delta==1&&pending>0;
        z[42+held]+=allow&&delta==1?pending:0;
        z[45+held]+=allow&&delta==1?lo(6,guess):0;
        z[48+held]+=reachable&&inPile>0;
        z[51+held]+=reachable&&nearby[k]>0;
        z[54+held]+=reachable&&u.side+side>0;
        z[57+held]+=u.near>0&&u.near+seen>=need;
        z[60]+=side&&held;
        z[61]+=side&&reachable;
        z[62]+=side&&after<3;
        z[63]+=side&&seen>side;
        z[64]+=side&&u.side>0;
        z[65]+=side>=2;
        z[66]+=owed&&!free&&inPile<=0;
        z[67]+=owed&&!free&&u.dim<=0;
        z[68]+=owed&&after==2&&total>=15;
        z[69]+=owed&&seen>0&&inPile>0;
        z[70]+=doublet&&total>=15;
        z[71]+=owed&&u.near>0&&!guaranteed;
        z[72]+=owed&&nearby[k]>0&&!guaranteed;
        z[73]+=owed&&!free&&pending==0;
        z[74]+=owed&&pending==2;
        z[75]+=guaranteed&&certain>need;
        z[76]+=reachable&&seen>need;
        z[77]+=reachable&&unlocked[k]>0;
        z[78]+=allow&&seen<need&&seen+removed>=need;
        z[79]+=owed&&!free&&u.side>0;
        if(k==face){
            z[124]=delta;
            z[125]=guaranteed;
            z[126]=reachable;
            z[127]=pending;
        }
    }
    z[80]=pairs;z[81]=hit;z[82]=ready;z[83]=soft;
    z[84]=direct;z[85]=known;z[86]=risk;z[87]=potential;z[88]=highest;
    z[89]=!ready;z[90]=!soft;
    z[91]=next>=4&&!ready;
    z[92]=next>=5&&!soft;
    z[93]=next>=5&&!pairs;
    z[94]=next>=5&&!pairs&&!soft&&!potential;
    z[95]=soft&&!ready;
}
} // namespace prospect
