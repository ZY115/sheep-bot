// Peak occupancy of a public, predecessor-closed union of up to four colors.
// One subset DP answers *all* possible first taps. No future board is loaded.
#include "../reach.hpp"
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace firstlook;
constexpr int Depth=4, States=1<<Depth;
struct Packet { Mask take, cover; unsigned colors; };
struct RecordCost { int best; Mask free; };

struct Planner {
    int quota, bar, kind[Max]{}, hand[K]{}, labels[K]{};
    Mask colors[K]{}, need[Max]{}, ready=0, picked[Depth]{};
    std::vector<Packet> matches[K];
    int packets=0, explored=0, allowed=0;
    unsigned char* dest;

    bool build(int n,int len,const int* tray,const int* rows,int d){
        if(n<1||n>Max||len<0||len>6||d<1||d>Depth)return false;
        quota=d;
        bar=len;
        for(int j=0;j<len;++j){
            int k=tray[j];
            if(k<0||k>=K||++hand[k]>2)return false;
            labels[k]|=1<<j;
        }
        int order[Max];
        auto row=[&](int i){return rows+5*i;};
        Mask blocked=0;
        for(int i=0;i<n;++i){
            order[i]=i;
            if(unsigned(row(i)[1])>1)return false;
            kind[i]=row(i)[0];
            if(kind[i]<-1||kind[i]>=K)return false;
            if(kind[i]<0)blocked|=bit(i);
            for(int j=2;j<=4;++j)if(std::abs(int64_t(row(i)[j]))>32000)return false;
        }
        std::sort(order,order+n,[&](int x,int y){return row(x)[4]>row(y)[4];});
        for(int v=0;v<n;++v){
            int i=order[v];
            if(kind[i]<0)continue;
            const int* t=row(i);
            bool valid=true;
            Mask path=bit(i);
            for(int j=0;j<n;++j){
                const int* u=row(j);
                if(i==j||u[4]<t[4]||std::abs(t[2]-u[2])>=8||std::abs(t[3]-u[3])>=8)continue;
                if(t[1]||u[4]==t[4]||(blocked&bit(j))){valid=false;break;}
                path|=need[j];
            }
            if(!valid||(!t[1]&&path==bit(i))||size(path)>3*d){
                blocked|=bit(i);
                continue;
            }
            need[i]=path;
            colors[kind[i]]|=bit(i);
            if(t[1])ready|=bit(i);
        }
        return true;
    }

    bool split(int k,int left,Mask candidates,Mask take,Mask cover){
        if(left){
            while(candidates){
                int i=pop(candidates);
                Mask c=cover|need[i];
                if(size(c)<=3*quota&&!split(k,left-1,candidates,take|bit(i),c))return false;
            }
            return true;
        }
        // All predecessors must be paid for, without a second group of the
        // same color or more than quota distinct colors in the closure.
        if(cover&colors[k]&~take)return true;
        unsigned used=1u<<k;
        Mask remain=cover&~take;
        while(remain){
            int v=kind[pop(remain)];
            used|=1u<<v;
            if(std::popcount(used)>quota||size(remain&colors[v])>=3-hand[v])return true;
            remain&=~colors[v];
        }
        if(++packets>40000)return false;
        matches[k].push_back({take,cover,used});
        return true;
    }

    void accept(int n,int label,Mask take){
        // The minimum peak for a prescribed first tile is either best or
        // best+1. Track exactly which first tiles can attain best at no cost.
        RecordCost table[States];
        Mask cover[States];
        table[0]={bar,~Mask(0)};
        cover[0]=0;
        for(unsigned s=1;s<(1u<<n);++s){
            cover[s]=cover[s&(s-1)]|picked[std::countr_zero(s)];
            int time=bar+size(cover[s])-1-3*(std::popcount(s)-1);
            int low=100;
            Mask ok=0;
            for(unsigned last=s;last;last&=last-1){
                RecordCost p=table[s^(last&-last)];
                int peak=std::max(time,p.best);
                if(peak>low)continue;
                Mask free=p.best==peak?p.free:~Mask(0);
                if(time==peak)free&=cover[s];
                if(peak<low){low=peak;ok=0;}
                ok|=free;
            }
            table[s]={low,ok};
        }
        auto t=table[(1<<n)-1];
        if(t.best>6)return;
        ++allowed;
        for(Mask r=take&ready;r;){
            int j=pop(r);
            int value=t.best+int(!(t.free&bit(j)));
            auto& current=dest[j*64+label];
            if(value<=6&&value<current)current=(unsigned char)value;
        }
    }

    bool visit(int n,int below,Mask take,Mask cover,unsigned chosen,unsigned must,int released){
        // Visit colors in strictly descending order. A required color that
        // was already skipped cannot be added again lower in the tree.
        for(int k=below-1;k>=0;--k){
            unsigned next=chosen|(1u<<k);
            if((must&~next)>>k)break;
            for(const auto& p:matches[k]){
                if(++explored>350000)return false;
                auto all=must|p.colors;
                if(std::popcount(all)>quota||(all&~next)>>k)continue;
                Mask after=take|p.take;
                Mask union_=cover|p.cover;
                Mask missing=union_&~after;
                if(missing){
                    if(n+1==quota||size(missing)>3*(quota-n-1))continue;
                    bool possible=true;
                    for(Mask rest=missing;rest;){
                        int h=kind[pop(rest)];
                        if(h>=k||size(rest&colors[h])>=3-hand[h]){possible=false;break;}
                        rest&=~colors[h];
                    }
                    if(!possible)continue;
                }
                picked[n]=p.cover;
                int row=released|labels[k];
                if(!missing)accept(n+1,row,after);
                if(n+1<quota&&!visit(n+1,k,after,union_,next,all,row))return false;
            }
        }
        return true;
    }
};
}

API int closure_table(int depth,int n,int len,const int* tray,const int* rows,
                      unsigned char* out,int* info){
    if(!tray||!rows||!out||!info)return -1;
    try {
        Planner p;
        if(!p.build(n,len,tray,rows,depth))return -1;
        std::fill_n(out,n*64,255);
        p.dest=out;
        bool ok=true;
        for(int k=0;k<K&&ok;++k)ok=p.split(k,3-p.hand[k],p.colors[k],0,0);
        if(ok)ok=p.visit(0,K,0,0,0,0,0);
        info[0]=p.packets;info[1]=p.explored;info[2]=p.allowed;
        return ok?0:1;
    } catch(...){return -2;}
}
