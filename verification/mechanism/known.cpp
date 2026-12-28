// Longest legal prefix on an incomplete, downward-closed observation graph.
// The player may stop only with at most target cards in the tray. A transient
// hand of six is allowed. No unknown face or item is ever introduced.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
using namespace std;

constexpr int N=256;
using U=uint64_t;
struct Mask{
    array<U,N/64> w{};
    void put(int i){w[i/64]|=U(1)<<(i%64);}
    void erase(int i){w[i/64]&=~(U(1)<<(i%64));}
    bool covers(const Mask& b)const{
        U v=0;
        for(int j=0;j<N/64;j++)v|=(b.w[j]&~w[j]);
        return v==0;
    }
    bool operator==(const Mask&)const=default;
};
struct Cell{int x,y,d,k;};
struct Op{int score,id;};
struct Search{
    int n,target,variant;
    U budget,visits=0,omitNodes=0,cuts=0,evicted=0;
    bool stopped=false;
    array<Cell,N> v;
    array<int,N> count{},route{};
    array<U,N> weight;
    array<Mask,N> below{};
    array<vector<int>,N> above;
    vector<Mask> cache;
    vector<unsigned char> filled;
    Mask removed,start;
    int length=0,bestPossible=0,residue=0,pruned=0;
    array<bool,N> pinned{};
    int keep=0,need=-1;
    bool constrained=false;
    Search(int size,int tray,int bits,U limit,int seed):n(size),target(tray),variant(seed),
        budget(limit),cache(1<<bits),filled(cache.size()){
        assert(n>=1&&n<=N&&bits>=2&&bits<=24&&target>=0&&target<=6);
        if(seed<0){constrained=true;variant=-seed-1;}
        mt19937_64 rng(74419+variant);
        for(int i=0;i<n;i++){
            auto& c=v[i];cin>>c.x>>c.y>>c.d>>c.k;
            assert(cin&&c.k>=0&&c.k<N&&(!i||c.d>=v[i-1].d));
            ++count[c.k];weight[i]=rng();
            for(int j=0;j<i;j++)if(max(abs(c.x-v[j].x),abs(c.y-v[j].y))<8){
                assert(v[j].d<c.d);
                below[j].put(i);above[i].push_back(j);
            }
        }
        if(constrained){
            cin>>keep>>need;
            assert(keep>=0&&keep<=n&&need>=0&&need<=n/3);
            for(int j=0;j<keep;j++){
                int i;cin>>i;
                assert(cin&&0<=i&&i<n&&!pinned[i]);
                route[j]=i;pinned[i]=true;
            }
        }
        for(int c:count)residue+=c%3;
        for(int i=0;i<n;i++)if(removed.covers(below[i]))start.put(i);
    }
    Mask advance(Mask free,int i)const{
        free.erase(i);
        for(int j:above[i])if(removed.covers(below[j]))free.put(j);
        return free;
    }
    bool witness(int left,int slots,Mask free,U key){
        // Pinned taps were replayed by the independent Python verifier.
        // No omission or reverse move may consume them.
        if(left==keep)return true;
        if(stopped||visits+omitNodes>=budget){stopped=true;return false;}
        const size_t bucket=key&(cache.size()-1);
        if(filled[bucket]&&cache[bucket]==removed)return false;
        ++visits;
        array<Op,N> ops;
        int q=0;
        for(int j=0;j<N/64;j++)for(U m=free.w[j];m;m&=m-1){
            int i=j*64+countr_zero(m);
            if(pinned[i])continue;
            int delta=count[v[i].k]%3 ? -1 : 2;
            if(slots+delta>6)continue;
            int draw=0;
            removed.put(i);
            for(int u:above[i])draw+=removed.covers(below[u]);
            removed.erase(i);
            int noise=variant?int(weight[i]%151):0;
            ops[q++]={draw*(variant%3==2?20:120)+noise-430*delta+3*int(above[i].size()),i};
        }
        sort(ops.begin(),ops.begin()+q,[](Op x,Op y){return x.score!=y.score?x.score>y.score:x.id<y.id;});
        for(int j=0;j<q;j++){
            int i=ops[j].id,k=v[i].k;
            int delta=count[k]%3 ? -1 : 2;
            removed.put(i);--count[k];route[left-1]=i;
            if(witness(left-1,slots+delta,advance(free,i),key^weight[i]))return true;
            ++count[k];removed.erase(i);
            if(stopped)return false;
        }
        evicted+=filled[bucket];
        cache[bucket]=removed;filled[bucket]=1;
        return false;
    }
    bool skip(int left,int largest,int loss,int slots,Mask free,U key){
        if(stopped||visits+omitNodes>=budget){stopped=true;return false;}
        ++omitNodes;
        if(!left){
            if(loss||slots>target)return false;
            ++cuts;
            return witness(length,slots,free,key);
        }
        if(largest<left||loss>left)return false;
        if(target<slots){
            // A card can only be skipped if all of its successors in the
            // forward game can also be skipped. Count an optimistic supply
            // of deletable cards for each outstanding residue class.
            array<int,N> supply{};
            Mask possible=removed;
            int total=0,missing=slots-target;
            for(int i=largest-1;i>=0;i--)if(!pinned[i]&&possible.covers(below[i])){
                possible.put(i);total++;
                int k=v[i].k;
                missing-=supply[k]++<count[k]%3;
            }
            if(total<left||missing>0)return false;
        }
        // Every omitted set must be a lower suffix in the covering graph.
        // Removing its members in descending topological index is unique.
        array<Op,N> ops;int q=0;
        for(int j=0;j<N/64;j++)for(U m=free.w[j];m;m&=m-1){
            int i=j*64+countr_zero(m);
            if(pinned[i]||i>=largest||i<left-1)continue;
            int drop=count[v[i].k]%3==0;
            if(drop>loss)continue;
            ops[q++]={i+(variant?int(weight[i]%128):0)-300*drop,i};
        }
        sort(ops.begin(),ops.begin()+q,[](Op a,Op b){return a.score!=b.score?a.score>b.score:a.id>b.id;});
        for(int j=0;j<q;j++){
            int i=ops[j].id,k=v[i].k,drop=count[k]%3==0;
            removed.put(i);--count[k];
            if(skip(left-1,i,loss-drop,slots+3*drop-1,advance(free,i),key^weight[i]))return true;
            ++count[k];removed.erase(i);
            if(stopped)return false;
        }
        return false;
    }
    void run(){
        // At a maximum length, either the graph is exhausted or the tray equals target:
        // if there is room for one more, some predecessor-free vertex is always legal.
        bool found=false;
        for(int g=0;g<=(n-residue)/3;g++){
            int omit=residue+3*g-target;
            if(omit<=0&&g)continue;
            omit=max(omit,0);
            length=n-omit;
            bestPossible=(n-residue)/3-g;
            if(bestPossible<need||length<keep)break;
            if(skip(omit,n,g,residue,start,0)){
                found=true;
                cout<<"found ";
                break;
            }
            if(stopped){cout<<"unknown ";length=0;break;}
            pruned++;
            assert(omit<n||constrained);
        }
        if(!found&&!stopped){
            assert(constrained);
            cout<<"excluded ";length=0;
        }
        cout<<bestPossible<<' '<<length<<' '<<visits<<' '<<omitNodes<<' '<<cuts<<' '<<pruned;
        for(int j=0;j<length;j++)cout<<' '<<route[j];
        cout<<'\n';
    }
};

int main(){
    int n,s,bits,v;
    U limit;
    while(cin>>n>>s>>bits>>limit>>v)Search(n,s,bits,limit,v).run();
}
