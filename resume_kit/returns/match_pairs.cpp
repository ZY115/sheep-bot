// Closed unions of one or two sets of matching cards in the projected public DAG.
#include "../reach.hpp"
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace firstlook;
struct Set {
    Mask take, need;
};
struct Index {
    Mask color[K]{},need[Max]{},ready=0;
    int kind[Max]{},in[K]{},label[K]{},bar=0;
    std::vector<Set> matches[K];
    int nsets=0,visited=0,closed=0;

    // Rows are (known face or -1, lit, x, y, z). Separate reserve slots
    // and the virtual one-tap return cards are at distinct x >= 1000.
    bool setup(int n,int len,const int* tray,const int* rows) {
        if(n<1||n>Max||len<0||len>6)return false;
        bar=len;
        for(int j=0;j<len;++j){
            int k=tray[j];
            if(k<0||k>=K||++in[k]>2)return false;
            label[k]|=1<<j;
        }
        Mask invalid=0;
        int order[Max];
        const auto R=[&](int i){return rows+5*i;};
        for(int i=0;i<n;++i){
            order[i]=i;
            kind[i]=R(i)[0];
            if(kind[i]>=K||kind[i]<-1||unsigned(R(i)[1])>1)return false;
            if(kind[i]<0)invalid|=bit(i);
            for(int j=2;j<=4;j++)if(R(i)[j]<-32000||R(i)[j]>32000)return false;
        }
        std::sort(order,order+n,[&](int a,int b){return R(a)[4]>R(b)[4];});
        for(int a=0;a<n;++a){
            int i=order[a];
            const auto t=R(i);
            if(kind[i]<0)continue;
            Mask u=bit(i);
            bool valid=true;
            for(int j=0;j<n;++j){
                const auto b=R(j);
                if(i==j||b[4]<t[4]||std::abs(t[2]-b[2])>=8||std::abs(t[3]-b[3])>=8)continue;
                if(t[1]||b[4]==t[4]||(invalid&bit(j))){valid=false;break;}
                u|=need[j];
            }
            if(!valid||(!t[1]&&u==bit(i))||size(u)>6){
                invalid|=bit(i);continue;
            }
            need[i]=u;
            color[kind[i]]|=bit(i);
            if(t[1])ready|=bit(i);
        }
        return true;
    }
    bool enumerate(int k,int left,Mask avail,Mask take,Mask cover){
        if(!left){
            if(cover&color[k]&~take)return true;
            Mask other=cover&~take;
            if(other){
                Mask q=other;
                int h=kind[pop(q)];
                if((other&~color[h])||size(other)>3-in[h])return true;
            }
            if(++nsets>32768)return false;
            matches[k].push_back({take,cover});
            return true;
        }
        while(avail){
            int i=pop(avail);
            Mask combined=cover|need[i];
            if(size(combined)<=6&&!enumerate(k,left-1,avail,take|bit(i),combined))return false;
        }
        return true;
    }
    bool solve(unsigned char* out) {
        for(int k=0;k<K;++k)
            if(!enumerate(k,3-in[k],color[k],0,0))return false;
        auto accept=[&](int removed, Mask selected,Mask first,Mask second){
            // If the first tap is fixed, the first completion takes at least
            // the size of a goal closure plus that tap if outside the closure.
            int length=size(selected);
            int a=size(first),b=second?size(second):100;
            int tail=second?length-4:0;
            if(tail+bar>6||std::min(a,b)+bar>7)return;
            ++closed;
            for(Mask x=ready&selected;x;){
                int j=pop(x);
                int time=std::min(a+int(!(bit(j)&first)),b+int(!(bit(j)&second)));
                int peak=bar+std::max(time-1,tail);
                if(peak>6)continue;
                auto& best=out[j*64+removed];
                best=std::min(best,static_cast<unsigned char>(peak));
            }
        };
        for(int k=0;k<K;++k)for(Set u:matches[k]){
            if(u.need==u.take)accept(label[k],u.take,u.need,0);
            for(int h=0;h<k;++h){
                if(u.need&~(u.take|color[h]))continue;
                for(Set v:matches[h]){
                    if(++visited>250000)return false;
                    if((u.need|v.need)!=(u.take|v.take))continue;
                    accept(label[k]|label[h],u.take|v.take,u.need,v.need);
                }
            }
        }
        return true;
    }
};
} // namespace

// A limit discards the entire index. Zero would also be a legal peak.
API int returns_table(int n,int len,const int* tray,const int* rows,unsigned char* out,int* info) {
    if(!tray||!rows||!out||!info)return -1;
    try{
        Index g;
        if(!g.setup(n,len,tray,rows))return -1;
        std::fill_n(out,n*64,255);
        bool ok=g.solve(out);
        info[0]=g.nsets;info[1]=g.visited;info[2]=g.closed;
        return ok?0:1;
    }catch(...){return -2;}
}
