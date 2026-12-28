// The same feature extractor is linked into the training encoder and the player.
// Its inputs are the public packet, a currently legal action and a proposal rank.
#pragma once
#include "belief.hpp"
#include <cstring>
namespace foresight {
constexpr int Width=416;
inline int resource(int a){return a==M?Move:a==U?Undo:a==S?Mix:a>=R?Life:0;}
inline void describe(Exit e,float* z){
    z[0]=e.length;z[1]=e.slots;z[2]=std::min(24,e.ways);z[3]=std::min(24,e.visible);
    z[4]=e.different;z[5]=e.depth;z[6]=e.all%8;z[7]=e.capped;
}
struct Position {
    Graph g;
    State s;
    Exit e;
    float root[128]{},bag[16]{};
    Mask open=0;
    int light[Types]{},dim[Types]{},pile[Types]{},total[Types]{};
    int publicHits=0;
    bool load(const int16_t* data,int len){
        if(len<10||data[0]>56||!g.load(data,len,s))return false;
        int n=0;
        for(int k=0;k<g.kinds;k++)n+=s.spare[k];
        if(n>3)return false;
        open=g.bright(s);
        for(Mask m=s.live;m;){
            int i=pop(m),k=s.face[i];
            if(bit(i)&open){light[k]++;pile[k]+=g.pos[i].pile>0;}
            else dim[k]++;
        }
        for(int k=0;k<g.kinds;k++){
            light[k]+=s.spare[k];
            total[k]=s.cnt[k]+light[k]+dim[k];
            publicHits+=s.cnt[k]==2&&light[k]>0;
        }
        g.features(s,root);
        Bag(g,s).describe(g,s,bag);
        e=exits(g,s);
        return true;
    }
    bool eligible(int a)const{
        int r=resource(a);
        if(r&&!(s.stock&r))return false;
        if(a==M||a==S)return s.n>=3;
        if(a==U)return s.n>=3&&s.last>=0;
        if(r==Life){
            if(s.n!=6||publicHits||(s.stock&(Move|Mix))||((s.stock&Undo)&&s.last>=0))return false;
            int i=a-R;
            return i>=0&&i<g.count&&i!=s.held&&(bit(i)&open&g.main);
        }
        if(a<0){
            if(a < -g.kinds||!s.spare[-1-a])return false;
        }else if(a>=g.count||a==s.held||!(bit(a)&open))return false;
        return s.n<6||s.cnt[g.color(s,a)]==2;
    }
    template<class F>void each(F add)const{
        for(Mask m=open;m;){
            int i=pop(m);
            if(eligible(i))add(i);
            else if(eligible(i+R))add(i+R);
        }
        for(int t=0;t<g.kinds;t++)if(eligible(-1-t))add(-1-t);
        for(int code:{M,U,S})if(eligible(code))add(code);
    }
    void features(int action,int rank,float* out)const{
        std::fill_n(out,Width,0.f);
        std::copy_n(root,128,out);std::copy_n(bag,16,out+256);
        describe(e,out+288);
        State q=s;
        const int item=resource(action);
        bool card=!item||item==Life;
        const int p=item==Life?action-R:action;
        const int k=card?g.color(s,p):action==U?int(s.face[s.last]):-1;
        g.advance(q,action);
        const bool hit=q.landed>s.landed;
        float a[128];g.features(q,a);
        for(int i=0;i<128;i++)out[128+i]=a[i]-root[i];
        Bag newbag(g,q,hit?k:-1);
        newbag.describe(g,q,out+272);
        // For shuffle the current geometry remains, but old faces cannot be
        // interpreted as a route. Only conditional pre-shuffle estimates apply.
        Exit post=action==S?Exit{}:exits(g,q);
        describe(post,out+296);
        auto f=out+304;
        f[0]=!item;f[1]=item==Move;f[2]=item==Undo;f[3]=item==Mix;f[4]=item==Life;
        f[5]=hit;f[6]=rank==0;f[7]=rank==1;f[8]=rank==2;f[9]=std::clamp(rank,-1,8);
        f[10]=publicHits;f[11]=q.n;f[12]=s.n;f[13]=card&&p<0;
        f[14]=post.depth+hit-e.depth;f[15]=post.slots-e.slots;
        f[16]=hit&&post.depth==0;f[17]=!hit&&publicHits;f[18]=publicHits&&s.n==5;
        f[19]=root[80];f[20]=a[80];f[21]=post.visible>0;f[22]=post.ways>0;
        f[23]=q.n==6&&!post.visible;
        f[24]=q.n==5&&!a[80]&&!a[81];
        f[25]=q.n==6&&!a[80];
        f[26]=q.n>=5&&!a[80];
        f[27]=q.n>=5&&!post.ways;
        if(k>=0){
            f[28]=s.cnt[k];f[29]=light[k];f[30]=dim[k];f[31]=pile[k];f[32]=s.spare[k];
            f[33]=g.cleared[k]/3;f[34]=total[k];f[35]=total[k]%3;
            f[36]=newbag.minimum[k];f[37]=std::max(0,15-newbag.total[k]);
            f[38]=s.cnt[k]+light[k]>=3;f[39]=total[k]>=3;
            for(int i=0;i<s.n;i++)if(s.tray[i]==k){f[40]=i+1;break;}
            f[41]=q.cnt[k]==2;f[42]=light[k]>1;f[43]=s.spare[k]>0;
            for(int i=0;i<std::min(3,s.n);i++)f[44]+=s.tray[i]==k;
        }
        if(card&&p>=0){
            auto pos=g.pos[p];
            f[45]=std::max(0,pos.pile);f[46]=pos.pile>0;f[47]=pos.x>=1000;
            f[48]=pos.y>=52;f[49]=std::min(std::abs(pos.x-28),28)/4.f;
            Mask next=g.bright(q)&~open;
            f[50]=size(g.under[p]&s.live);f[51]=size(next);
            for(Mask m=g.under[p]&s.live;m;){
                int j=pop(m),u=q.face[j];
                bool freed=next&bit(j);
                f[52]+=freed&&q.cnt[u]==2;f[53]+=freed&&q.cnt[u]>0;
                f[54]+=freed&&s.cnt[u]==2&&light[u]>0;
                f[55]+=freed&&u==k;
                f[56]+=q.cnt[u]==2;f[57]+=q.cnt[u]==1;
                f[58]+=u==k;f[59]+=total[u]>=3;
                f[60]+=size(g.above[j]&q.live)==1;
                f[61]+=freed&&total[u]>=3;
            }
            f[62]=f[46]&&publicHits;f[63]=f[46]&&q.n<6;
            f[64]=f[46]&&s.cnt[k]>0;f[65]=f[46]&&light[k]>1;
            f[66]=f[46]&&e.depth==0;f[67]=f[46]&&bool(q.stock&Undo);
        }
        int v=0;
        for(int j=0;j<s.n;j++){
            int t=s.tray[j];bool old=j<3;
            f[68+v++]=int(s.cnt[t]==2)+2*(light[t]>0)+4*(total[t]>=3);
            if(old){
                f[74]+=total[t]<3;f[75]+=light[t]>0;f[76]+=s.cnt[t]==2;
                f[77]+=dim[t]>0;f[78]+=light[t]+s.cnt[t]>=3;
            }
        }
        for(int j=0;j<q.n;j++){
            int t=q.tray[j];
            if(j<3){
                f[79]+=newbag.main[t]+newbag.other[t]<3;f[80]+=newbag.free[t]>0;
                f[81]+=q.cnt[t]==2;f[82]+=newbag.free[t]+q.cnt[t]>=3;
            }else{
                f[83]+=newbag.free[t]+q.cnt[t]>=3;
                f[84]+=q.cnt[t]==2;f[85]+=newbag.free[t]>0;
            }
        }
        if(action!=S&&q.n>=3&&(q.stock&Move)){
            State m=q;g.advance(m,M);
            describe(exits(g,m,2,96),f+86);
        }
        if(action!=S&&q.n>=4&&(q.stock&Undo)&&q.last>=0){
            State u=q;g.advance(u,U);
            describe(exits(g,u,2,96),f+94);
        }
        // Mass assigned to a helpful next face by the minimum-completion model.
        for(int t=0;t<g.kinds;t++){
            float w=float(newbag.minimum[t])/std::max(1,newbag.low);
            if(q.cnt[t]==2){f[102]+=w;f[103]+=.5f;}
            if(q.cnt[t]==1&&newbag.free[t])f[104]+=w;
            if(q.cnt[t]+newbag.free[t]==2)f[105]+=w;
            if(newbag.free[t]>=2)f[106]+=w;
        }
        f[107]=f[46]*f[102];f[108]=f[46]*f[104];f[109]=f[46]*f[105];
        f[110]=q.n<=5&&bool(q.stock&Undo)&&q.last>=0;f[111]=card&&p>=0&&q.last==p;
    }
};
} // namespace foresight
