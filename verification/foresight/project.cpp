// Generate independent imagined futures using only the public packet and action.
// Outcome labels, per-deal split keys and sampling metadata stay outside inference.
#include "future.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <vector>
#include <mutex>
#include <thread>
#include <atomic>

namespace data {
namespace fs=std::filesystem;
using namespace foresight;
using forecast::WidthSim;
constexpr int Worlds=6,Plies=12;
struct Row {
    int32_t key,step,example,num;
    int32_t action;
    _Float16 x[WidthSim];
};
static_assert(sizeof(Row)==20+2*WidthSim);
struct Counts {int64_t samples=0,arms=0;};
Counts convert(fs::path path,fs::path dest,int start){
    Counts counts;
    check(fs::exists(path)&&!fs::exists(dest),"feature file missing or already present");
    auto tmp=dest.string()+".pending";
    std::ifstream in(path,std::ios::binary);
    std::ofstream out(tmp,std::ios::binary);
    int32_t head[4];
    std::vector<int16_t> packet;
    while(in.read((char*)head,sizeof head)){
        auto [key,len,n,proposed]=head;
        check(key>=start&&key<start+16&&len>=10&&len<500&&n>=2&&n<=14,"invalid sample");
        packet.resize(len);in.read((char*)packet.data(),2*len);
        Position pos;
        check(pos.load(packet.data(),len),"public features");
        for(int i=0;i<n;i++){
            Row row;
            row.key=key;row.step=pos.s.past;row.example=int(counts.samples);row.num=n;
            int16_t target[16];
            check(bool(in.read((char*)target,sizeof target)),"short labels");
            int act=target[0];row.action=act;
            if(!pos.eligible(act)){
                std::cerr<<"ineligible "<<key<<" "<<i<<" "<<act<<" slots "<<pos.s.n
                         <<" stock "<<pos.s.stock<<" held "<<pos.s.held<<std::endl;
                throw std::logic_error("label legality");
            }
            check(i||act==proposed,"incumbent mismatch");
            float a[WidthSim];forecast::Future(pos).summary(act,Worlds,Plies,a);
            for(int j=0;j<WidthSim;j++){
                check(std::abs(a[j])<=10000,"invalid float");
                row.x[j]=_Float16(a[j]);
            }
            out.write((char*)&row,sizeof row);
        }
        counts.arms+=n;counts.samples++;
    }
    check(in.eof()&&in.gcount()==0,"unfinished input");
    out.close();check(bool(out),"feature output");
    fs::rename(tmp,dest);
    return counts;
}
int run(int argc,char** argv){
    check(argc==6,"encode folder dest start end jobs");
    int start=std::stoi(argv[3]),end=std::stoi(argv[4]),jobs=std::stoi(argv[5]);
    check(start>=0&&end>start&&start%16==0&&end%16==0&&jobs>=1&&jobs<=16,"bounds");
    auto src=fs::path(argv[1]),dst=fs::path(argv[2]);
    check(fs::is_directory(src)&&fs::is_directory(dst),"directories");
    auto begin=std::chrono::steady_clock::now();
    std::atomic<int> next{start};std::mutex lock;
    Counts total;
    std::exception_ptr failure;std::atomic<bool> quit{false};
    auto worker=[&](){
        try{
            for(;;){
                int i=next.fetch_add(16);
                if(i>=end||quit)return;
                auto name=std::to_string(i)+".bin";
                auto one=convert(src/name,dst/name,i);
                std::lock_guard<std::mutex> guard(lock);
                total.samples+=one.samples;total.arms+=one.arms;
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
    std::cout<<start<<".."<<end<<": "<<total.samples<<" states, "<<total.arms<<" actions, "
             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<" s"<<std::endl;
    return 0;
}
}
int main(int argc,char** argv){
    try{return data::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
