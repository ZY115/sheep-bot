// Exact chance nodes until the next triple under the explicit stack-only model.
// The only live information is the public graph, tray and a proposed unseen urn.
// Ordinary hidden cards are excluded. They are not treated as known misses.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace chance {
using namespace std;
using Mask=uint64_t;
constexpr int N=64,K=24,P=3;
Mask bit(int i){return Mask(1)<<i;}
int pop(Mask& m){int i=countr_zero(m);m&=m-1;return i;}
struct Tile {int x,y,z,k,pile,lit;};
struct Head {int first,k,left;};
struct Position{
    int n=0,k=0,slots=0,piles=0;
    Head head[P]{};
    int tray[K]{},bag[K]{},virtuals[K]{};
    Mask require[N]{},face[K]{},taken=0,denied=0,bright=0;
    Tile tiles[N]{};
    bool replace=false;
    double same=1.;
    uint64_t nodes=0;
    bool load(int count,int kinds,const int* input,const int* hand,const int* urn){
        if(count<1||count>N||kinds<1||kinds>K)return false;
        n=count;k=kinds;
        for(int j=0;j<k;j++){
            if(hand[j]<0||hand[j]>2||urn[j]<0||urn[j]>512)return false;
            slots+=tray[j]=hand[j];bag[j]=urn[j];
        }
        if(slots<2||slots>6)return false;
        for(int i=0;i<n;i++){
            auto& t=tiles[i];
            const int* f=input+i*6;
            t={f[0],f[1],f[2],f[3],f[4],f[5]};
            if(t.k<0||t.k>=k||t.pile>32||t.lit<0||t.lit>1)return false;
            if(t.pile>0&&t.lit){
                if(piles==P)return false;
                head[piles++]={i,t.k,t.pile};
            }
            if(t.lit)bright|=bit(i);
        }
        // The caller sorts from exposed to covered. Ties that overlap are ambiguous.
        for(int i=0;i<n;i++){
            const auto& x=tiles[i]; Mask need=0;
            if(i&&x.z>tiles[i-1].z)return false;
            for(int j=0;j<i;j++){
                const auto& y=tiles[j];
                if(abs(x.x-y.x)>=8||abs(x.y-y.y)>=8)continue;
                if(x.z==y.z||x.lit)return false;
                need|=require[j];
            }
            if((!x.lit&&!need)||(need&denied))denied|=bit(i);
            require[i]=need|bit(i);
            if(!(bit(i)&denied))face[x.k]|=bit(i);
        }
        return true;
    }
    bool collect(Mask options,int need,Mask used,int budget)const{
        if(need==0)return true;
        if(popcount(options)<need)return false;
        while(options){
            int i=pop(options);
            Mask next=used|(require[i]&~taken);
            if(popcount(next)<=budget&&collect(options,need-1,next,budget))return true;
        }
        return false;
    }
    bool ready(int color)const{
        int need=3-tray[color],free=min(need,virtuals[color]);
        return free<=7-slots&&collect(face[color]&~taken,need-free,0,7-slots-free);
    }
    bool any()const{
        for(int j=0;j<k;j++)if(ready(j))return true;
        return false;
    }
    // If a known-only group is impossible, a successful sequence must
    // expose a new card by taking a stack head. Bring its first reveal
    // forward. Before the first group, all nonrevealing taps commute
    // with that head, and all earlier prefixes occupy at most six slots.
    double best(){
        if(slots==6)return 0.;
        double p=0.;
        for(int h=0;h<piles;h++)if(head[h].left)
            p=max(p,reveal(h));
        return p;
    }
    double reveal(int h){
        if(slots>=6)return 0.;
        ++nodes;
        auto& next=head[h];
        const auto before=next;
        if(before.first>=0)taken|=bit(before.first);
        else --virtuals[before.k];
        ++tray[before.k];++slots;
        next.first=-1;--next.left;
        double value=0.,normalizer=0.;
        for(int j=0;j<k;j++){
            if(!bag[j])continue;
            double weight=bag[j]*(before.k==j?same:1.);
            if(!weight)continue;
            normalizer+=weight;
            next.k=j;
            ++virtuals[j];
            bag[j]-=!replace;
            // Other colors cannot newly become completable without using a new face.
            double v=ready(j)?1.:best();
            value+=weight*v;
            bag[j]+=!replace;
            --virtuals[j];
        }
        next=before;
        if(before.first>=0)taken&=~bit(before.first);
        else ++virtuals[before.k];
        --tray[before.k];--slots;
        return normalizer?value/normalizer:0.;
    }
    double first(int i){
        for(int j=0;j<piles;j++)if(i==head[j].first)return reveal(j);
        if(slots==6)return 0.;
        taken|=bit(i);++tray[tiles[i].k];++slots;
        double p=best();
        --slots;--tray[tiles[i].k];taken&=~bit(i);
        return p;
    }
};
} // namespace chance

extern "C" __declspec(dllexport) int evaluate_group(int n,int k,const int* tiles,const int* tray,
        const int* counts,int replacement,double same,int selected,double* out){
    using namespace chance;
    Position p;
    if(!isfinite(same)||same<=0||same>16||selected>=n||!p.load(n,k,tiles,tray,counts))return -1;
    p.replace=replacement;p.same=same;
    for(int i=0;i<n+1;i++)out[i]=-1.;
    out[n]=0;
    if(p.any())return 1;
    for(Mask m=p.bright;m;){
        int i=pop(m);
        if(selected>=0&&selected!=i&&p.tiles[i].pile<=0)continue;
        out[i]=p.first(i);
    }
    out[n]=double(p.nodes);
    return 0;
}
