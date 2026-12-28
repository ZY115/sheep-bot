// Exact, diagnostic-only tray-cap search in either topological direction.
// The reverse tray after removing a suffix with k tiles of a type is (-k mod 3).
// Cache full bitsets. Hash collisions cannot merge distinct states.
#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
using namespace std;

constexpr int N=320;
using U=uint64_t;
struct Mask {
    array<U,N/64> a{};
    void set(int i){a[i/64]|=U(1)<<(i%64);}
    void clear(int i){a[i/64]&=~(U(1)<<(i%64));}
    bool contains(int i)const{return a[i/64]>>(i%64)&1;}
    bool contains(Mask b)const{
        U v=0;
        for(int i=0;i<N/64;i++)v|=b.a[i]&~a[i];
        return !v;
    }
    bool operator==(const Mask&)const=default;
};
static U mix(U x){
    x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;
    x^=x>>27;x*=0x94d049bb133111ebULL;
    return x^(x>>31);
}
struct Cache {
    vector<Mask> keys;
    vector<unsigned char> used;
    size_t count=0,mask;
    Cache(int bits):keys(size_t(1)<<bits),used(keys.size()),mask(keys.size()-1){}
    bool hit(const Mask& v,U hash) {
        size_t p=hash&mask;
        while(used[p]) {
            if(keys[p]==v)return true;
            p=(p+1)&mask;
        }
        // Entries are exact. Bypass storage at high load, never treat the new key as a hit.
        if(count<keys.size()*2/3){used[p]=1;keys[p]=v;count++;}
        return false;
    }
};
struct Spot{int x,y,d,k;};
struct Step{int score,id;};
struct Search {
    int n,reverse,cap,variant;
    U limit,visits=0,hits=0;
    Cache table;
    array<Spot,N> t;
    array<Mask,N> pre{};
    array<vector<int>,N> post;
    array<int,N> kind{},degree{},taken{},path{};
    array<U,N> salt{};
    Mask used;
    int far=0,peak=0;
    bool stopped=false;
    Search(int n_,int dir,int cap_,U limit_,int bits,int v):
        n(n_),reverse(dir),cap(cap_),variant(v),limit(limit_),table(bits) {
        assert(n>0 && n<=N && (dir==0 || dir==1) && cap>=2 && cap<=6);
        for(int i=0;i<n;i++){
            auto& [x,y,z,k]=t[i]; cin>>x>>y>>z>>k;
            assert(cin && k>=0 && k<N);
            kind[i]=k;salt[i]=mix(i+130003);
        }
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){
            if(i==j || abs(t[i].x-t[j].x)>=8 || abs(t[i].y-t[j].y)>=8)continue;
            assert(t[i].d!=t[j].d);
            if((t[i].d<t[j].d)^reverse){
                pre[j].set(i);
                post[i].push_back(j);
            }
        }
        for(int i=0;i<n;i++)degree[i]=int(post[i].size());
    }
    int diff(int c)const{
        return reverse ? (c%3 ? -1 : 2) : (c%3==2 ? -2 : 1);
    }
    bool dfs(int d,int fill,U hash,Mask open) {
        far=max(far,d);
        if(d==n){assert(!fill);return true;}
        if(visits>=limit){stopped=true;return false;}
        // Every transition increases d. An identical node cannot be on the current stack.
        if(table.hit(used,hash)){hits++;return false;}
        visits++;
        array<Step,N> options;
        int count=0;
        for(int j=0;j<N/64;j++)for(U m=open.a[j];m;m&=m-1){
            const int i=64*j+countr_zero(m);
            const int delta=diff(taken[kind[i]]);
            if(fill+delta>cap)continue;
            int draw=0;
            used.set(i);
            for(int k:post[i])draw+=used.contains(pre[k]);
            used.clear(i);
            int noise=variant ? int(mix(hash^salt[i]^mix(variant))%89) : 0;
            int bonus=variant%4==1 ? degree[i]*25 : variant%4==2 ? -degree[i] : degree[i]*3;
            int gain=variant%4==3 ? 16 : 120;
            options[count++]={gain*draw+bonus-600*delta+noise,i};
        }
        sort(options.begin(),options.begin()+count,[](Step p,Step q){
            return p.score!=q.score?p.score>q.score:p.id<q.id;
        });
        for(int j=0;j<count;j++){
            int i=options[j].id,k=kind[i];
            int slots=fill+diff(taken[k]);
            assert(slots>=0 && slots<=cap && !used.contains(i));
            used.set(i);taken[k]++;path[d]=i;
            Mask next=open;next.clear(i);
            for(int u:post[i])if(used.contains(pre[u]))next.set(u);
            if(dfs(d+1,slots,hash^salt[i],next)){
                peak=max(peak,slots);
                return true;
            }
            if(stopped)return false;
            used.clear(i);taken[k]--;
        }
        return false;
    }
    void run(){
        Mask start;
        for(int i=0;i<n;i++)if(used.contains(pre[i]))start.set(i);
        bool ok=dfs(0,0,0,start);
        cout<<(ok?"found":stopped?"unknown":"impossible")<<' '<<visits<<' '<<hits<<' '<<far<<' '<<peak;
        if(ok)for(int i=0;i<n;i++)cout<<' '<<path[reverse?n-i-1:i];
        cout<<endl;
    }
};

int main(){
    int n,dir,cap,bits,v; U limit;
    while(cin>>n>>dir>>cap>>limit>>bits>>v){
        assert(bits>=4 && bits<=27 && limit>0);
        Search(n,dir,cap,limit,bits,v).run();
    }
}
