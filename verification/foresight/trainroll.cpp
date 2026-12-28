// Counterfactual labels on private synthetic deals. Root selection and all features
// depend only on the public state, never on whether the policy eventually wins.
#include "judge.hpp"
#include "continuation.hpp"
#include <iostream>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <mutex>
#include <atomic>
#include <thread>
#include <iomanip>
#include <sstream>

namespace roll {
using namespace practice_f;
using namespace foresight;

struct Stats {
    int64_t games=0,frames=0,arms=0,decisions=0,won=0,shuffled=0;
    Stats& operator+=(const Stats& t){
        games+=t.games;frames+=t.frames;arms+=t.arms;decisions+=t.decisions;
        won+=t.won;shuffled+=t.shuffled;return *this;
    }
};
inline int closing(const Seen& s){
    // A baseline continuation can exploit known clears, and delays spending
    // resources until forced. Reported outcomes are specific to this policy.
    int in[Types]{},free[Types]{};
    for(int i=0;i<s.n;i++)in[s.bar[i]]++;
    for(int j=0;j<s.count;j++)if(s.tiles[j].lit&&j!=s.held)free[s.tiles[j].k]++;
    int n=0;
    for(int k=0;k<s.kinds;k++)if(in[k]+free[k]+s.out[k]>=3&&3-in[k]<=7-s.n)n++;
    return n;
}
inline std::vector<int> slate(const Seen& s,const Order& order,std::mt19937& rng){
    std::vector<int> choices;
    auto add=[&](int a){
        if(a!=Fail&&std::find(choices.begin(),choices.end(),a)==choices.end())choices.push_back(a);
    };
    add(order.begin);
    if((s.stock&Move)&&s.n>=3)add(M);
    if((s.stock&Undo)&&s.last>=0&&s.n>=3)add(U);
    if((s.stock&Mix)&&s.n>=3)add(S);
    if(order.begin>=R){
        for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&s.tiles[i].x<1000)add(R+i);
    }else{
        for(int i:order.list)if(i>=0&&s.tiles[i].pile>0)add(i);
        for(int i:order.list)if(i<0||s.hit(i))add(i);
        for(int i:order.list)add(i);
    }
    // Always retain the incumbent, item alternatives, piles and top ranks.
    if(choices.size()>14){
        std::shuffle(choices.begin()+10,choices.end(),rng);choices.resize(14);
    }
    return choices;
}
inline bool select(const Seen& s,const Order& o,std::mt19937& rng){
    if(s.count>56||s.past<45||s.n<2||o.begin==Fail)return false;
    if(o.begin==M||o.begin==U||o.begin==S||o.begin>=R)return true;
    int n=closing(s);
    const bool later=!(s.stock&Move);
    const int rate=s.n==6?12:s.n<3?(later?5:2):!n?(s.n>=5?80:42):
                 (s.n>=4&&n==1?(later?30:18):(later?9:4));
    return int(rng()%100)<rate;
}

struct Target {
    int16_t act,rank,free,one,three,six,nine,finals,left,steps,stock,spent,reason,newFaces,newBright,newHit;
};
static_assert(sizeof(Target)==32);
inline bool resource(int a){return a==M||a==U||a==S||a>=R;}
inline int countFree(const Seen& s){
    int n=0;for(int i=0;i<s.count;i++)n+=s.tiles[i].lit;return n;
}

Target simulate(const Continue& player,const World& original,const Seen& s,const Mapping& map,
                int act,int rank,Stats& log){
    World w=original;
    int plays=0,h0=original.hits,free=-1,reason=0;
    Target t{};t.act=int16_t(act);t.rank=int16_t(rank);
    w.play(act,map);
    Seen q;Mapping ids;
    while(w.left()){
        w.observe(q,ids);
        if(!plays&&!resource(act)){
            t.newFaces=q.count-s.count+(act>=0);
            t.newBright=countFree(q)-countFree(s)+(act>=0);
            t.newHit=closing(q)>0;
        }
        Order o=player.rank(q);
        plays++;
        if(o.begin==Fail)break;
        if(resource(o.begin)&&free<0){free=w.hits-h0;reason=o.begin>=R?8:o.begin==S?4:o.begin==U?2:1;}
        w.play(o.begin,ids);
        check(plays<=w.deck->n+16,"training branch loop");
    }
    w.audit();log.decisions+=plays;log.shuffled+=act==S;
    const int a=w.hits-h0;
    t.free=free<0?a:free;t.one=a>=1;t.three=a>=3;t.six=a>=6;t.nine=a>=9;
    t.finals=a;t.left=w.left()/3;t.steps=w.steps-original.steps;t.stock=w.stock;
    t.spent=std::popcount(unsigned(original.stock^w.stock));t.reason=reason;
    return t;
}
template<class T>void write(std::ostream& out,const T* p,size_t n){
    out.write(reinterpret_cast<const char*>(p),sizeof(T)*n);
}

void deal(const Continue& player,int key,const Scene& d,std::ostream& out,Stats& log){
    std::mt19937 rng(uint32_t(key)*0x2135ac7u+82717u);
    int grant=7|((rng()%2)?8:0);
    World w(d,grant);
    Seen s;Mapping map;std::vector<int16_t> raw;
    int calls=0;
    while(w.left()){
        w.observe(s,map);
        auto order=player.rank(s);
        int main=order.begin;
        if(main==Fail)break;
        if(select(s,order,rng)){
            auto actions=slate(s,order,rng);
            if(actions.size()>=2){
                s.encode(raw);
                // Commit the entire slate before any labels are computed.
                int32_t head[]={key,int(raw.size()),int(actions.size()),main};
                write(out,head,4);write(out,raw.data(),raw.size());
                for(int act:actions){
                    auto pos=std::find(order.list.begin(),order.list.end(),act);
                    int rank=pos==order.list.end()?-1:int(pos-order.list.begin());
                    auto row=simulate(player,w,s,map,act,rank,log);
                    write(out,&row,1);
                }
                log.frames++;log.arms+=actions.size();
            }
        }
        // Modest exploration of early use, including pre-shuffle inventory
        // combinations that are rare under the passive behavior policy.
        if(s.n>=3&&s.n<6&&s.past>=60&&closing(s)==0){
            if((s.stock&Move)&&rng()%100u<unsigned(s.n==5?27:9))main=M;
            else if(!(s.stock&Move)&&(s.stock&Mix)&&rng()%100u<15)main=S;
            else if((s.stock&Undo)&&s.last>=0&&rng()%100u<5)main=U;
        }
        w.play(main,map);
        check(++calls<=d.n+16,"loop");
    }
    w.audit();log.won+=!w.left();log.games++;log.decisions+=calls;
}
namespace fs=std::filesystem;
int run(int argc,char** argv){
    check(argc==6,"trainroll binary-deals dest start end jobs");
    int first=std::stoi(argv[3]),last=std::stoi(argv[4]),jobs=std::stoi(argv[5]);
    check(first>=0&&last>first&&jobs>0&&jobs<=16,"bounds");
    auto dst=fs::path(argv[2]);
    check(fs::is_directory(dst),"missing output directory");
    std::vector<std::string> deck;
    std::ifstream body(argv[1],std::ios::binary);
    for(int i=0;i<last;i++){
        int32_t len=0;
        body.read(reinterpret_cast<char*>(&len),4);
        check(len>0&&len<=8192,"bad input deck length");
        deck.emplace_back(len,' ');
        body.read(deck.back().data(),len);check(bool(body),"short deck");
    }
    Continue model;model.load();
    auto start=std::chrono::steady_clock::now();
    std::atomic<int> next{first};std::mutex lock;
    Stats all;std::exception_ptr failure;std::atomic<bool> quit{false};
    auto worker=[&](){
        try{
            for(;;){
                int begin=next.fetch_add(16);
                if(begin>=last||quit)return;
                int end=std::min(begin+16,last);
                auto name=dst/(std::to_string(begin)+".bin");
                check(!fs::exists(name),"refusing to overwrite");
                auto temp=name.string()+".pending";
                std::ofstream file(temp,std::ios::binary);
                Stats part;
                for(int i=begin;i<end;i++){
                    std::istringstream in(deck[i]);
                    Scene d(in,1152891u+uint32_t(i)*0x14fedc93u);
                    deal(model,i,d,file,part);
                }
                file.close();check(bool(file),"output failed");fs::rename(temp,name);
                std::lock_guard<std::mutex> guard(lock);
                all+=part;
                if(all.games%160==0||all.games==last-first||all.games==16){
                    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                    std::cout<<all.games<<" deals "<<all.frames<<" states "<<all.arms<<" arms "<<all.decisions
                             <<" decisions "<<all.won<<" wins "<<std::fixed<<std::setprecision(2)<<sec<<" s"<<std::endl;
                }
            }
        }catch(...){
            std::lock_guard<std::mutex> guard(lock);
            if(!failure)failure=std::current_exception();quit=true;
        }
    };
    std::vector<std::thread> pool;
    for(int i=0;i<jobs;i++)pool.emplace_back(worker);
    for(auto& th:pool)th.join();
    if(failure)std::rethrow_exception(failure);
    return 0;
}
}
int main(int argc,char** argv){
    try{return roll::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
