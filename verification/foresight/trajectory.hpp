#pragma once
// Counterfactual recovery trials. The reference is played once per game.
// Select candidate pairs before rolling the challenger. No filtering by outcome.
#include "judge.hpp"
#include "mentor.hpp"
#include <filesystem>
#include <sstream>
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <thread>
#include <atomic>
#include <mutex>
namespace expansion {
using namespace recovery;
using namespace practice_f;
using forecast::Hold;
constexpr int Imagine=4;
struct Span {
    int16_t a=0,left=0,gain=0,turns=0,before=0,spent=0,remaining=0,at8=0,at16=0,at32=0,clear=0,jam=0;
};
struct Row {
    int32_t game,site;
    Span root,other;
    _Float16 context[Shared],base[Core],alternative[Core];
};
static_assert(sizeof(Row)==56+2*(Shared+2*Core));

struct Timeline {
    struct Mark {int credits,stock,action;};
    Mark list[Max+24];
    int count=0;
    void add(const World& w,int a){
        check(count<Max+22,"trajectory bound");list[count++]={w.hits,w.stock,a};
    }
    Span label(int start,const World& w)const{
        Span out{};
        auto ini=list[start];
        auto after=[&](int k){return (start+k<count?list[start+k].credits:w.hits)-ini.credits;};
        out.a=int16_t(ini.action);out.left=w.left()/3;out.gain=w.hits-ini.credits;
        out.turns=count-start;out.remaining=w.stock;out.spent=std::popcount(unsigned(w.stock^ini.stock));
        out.at8=after(8);out.at16=after(16);out.at32=after(32);
        out.before=out.gain;out.jam=out.turns;out.clear=out.turns+1;
        for(int i=start;i<count;i++){
            if(after(i-start+1)>0){out.clear=i-start+1;break;}
        }
        for(int i=start+1;i<count;i++)if(resource(list[i].action)){
            out.before=list[i].credits-ini.credits;out.jam=i-start;break;
        }
        return out;
    }
};

struct Stats {
    int64_t games=0,sites=0,arms=0,decisions=0,win=0,saved=0,lost=0;
    void add(const Stats& b){
        games+=b.games;sites+=b.sites;arms+=b.arms;decisions+=b.decisions;
        win+=b.win;saved+=b.saved;lost+=b.lost;
    }
};

inline bool snapshot(const Seen& s,Position& pos){
    if(s.count>56||s.kinds>24)return false;
    std::vector<int16_t> msg;s.encode(msg);
    return pos.load(msg.data(),int(msg.size()));
}
inline int proposed(const Seen& s,const Order& o){
    if(resource(o.begin)||o.begin==Fail||s.n!=5||s.hit(o.begin))return o.begin;
    // Limit the reference to visible reasoning. A pending group postpones M.
    if(s.stock&Move){
        bool known=false;
        for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&s.hit(i))known=true;
        for(int k=0;k<s.kinds;k++)if(s.out[k]&&s.heldCount(k)==2)known=true;
        if(!known){
            Position p;
            if(snapshot(s,p)&&!p.e.depth&&!p.e.capped)return M;
        }
    }
    if(!s.pairCount()&&!s.heldCount(s.kind(o.begin))){
        for(int a:o.list)if(s.heldCount(s.kind(a)))return a;
        if(s.stock&Move)return M;
        if(s.stock&Mix)return S;
        if((s.stock&Undo)&&s.last>=0)return U;
    }
    return o.begin;
}
template<int N>void compress(_Float16 (&dest)[N],const float* src){
    for(int i=0;i<N;i++){
        check(std::abs(src[i])<10000,"invalid descriptor");
        dest[i]=_Float16(src[i]);
    }
}

namespace fs=std::filesystem;
template<class Function>int run(int argc,char** argv,Function play){
    check(argc==7,"grow source folder first last per-shard jobs");
    auto src=fs::path(argv[1]),dest=fs::path(argv[2]);
    int first=std::stoi(argv[3]),last=std::stoi(argv[4]),per=std::stoi(argv[5]),jobs=std::stoi(argv[6]);
    check(jobs>0&&jobs<=16&&first>=0&&first<last&&per%16==0,"bounds");
    auto clock=std::chrono::steady_clock::now();
    Mentor model;model.load();
    Stats all;
    for(int part=first;part<last;part++){
        auto from=src/(std::to_string(part)+".deals");
        std::ifstream in(from,std::ios::binary);check(bool(in),"missing pack");
        std::vector<std::string> decks;
        for(int i=0;i<per;i++){
            int32_t len=0;in.read((char*)&len,4);check(len>0&&len<=8192,"deck length");
            decks.emplace_back(len,' ');in.read(decks.back().data(),len);check(bool(in),"short deck");
        }
        std::atomic<int> cursor{0};std::atomic<bool> quit{false};std::mutex lock;
        std::exception_ptr err;
        auto worker=[&](){
            try{
                for(;;){
                    int begin=cursor.fetch_add(16);
                    if(begin>=per||quit)return;
                    std::string stem=std::to_string(part*per+begin);
                    auto dst=dest/(stem+".bin"),tmp=dest/(stem+".pending");
                    check(!fs::exists(dst)&&!fs::exists(tmp),"existing batch");
                    std::ofstream out(tmp,std::ios::binary);
                    Stats log;
                    for(int i=begin;i<begin+16;i++){
                        int id=part*per+i;
                        std::istringstream input(decks[i]);
                        Scene d(input,32904131u+27652889u*uint32_t(id));
                        play(model,id,d,out,log);
                    }
                    out.close();check(bool(out),"write failed");fs::rename(tmp,dst);
                    std::lock_guard<std::mutex> keep(lock);
                    all.add(log);
                    if(all.games%800==0||all.games==16||all.games==160||all.games==(last-first)*per){
                        std::cout<<all.games<<" games "<<all.sites<<" sites "<<all.arms<<" pairs "
                                 <<all.decisions<<" decisions "<<all.win<<" wins "<<all.saved<<"/"<<all.lost
                                 <<" flips "<<std::fixed<<std::setprecision(1)
                                 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-clock).count()
                                 <<" s"<<std::endl;
                    }
                }
            }catch(...){
                std::lock_guard<std::mutex> keep(lock);
                if(!err)err=std::current_exception();
                quit=true;
            }
        };
        std::vector<std::thread> group;
        for(int j=0;j<jobs;j++)group.emplace_back(worker);
        for(auto& t:group)t.join();
        if(err)std::rethrow_exception(err);
    }
    return 0;
}
}
