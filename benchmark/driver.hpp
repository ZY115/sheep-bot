// 仅由 verification/blind/race.cpp 在 STATION 模式引入。没有 UI、网络、脚本和手机接口。
#include "data.hpp"
#include "version.hpp"
#include <charconv>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>

namespace fs = std::filesystem;
struct Input { int id; Level board; };
struct Result {
  int wins=0,steps=0,decisions=0,reviews=0,invalid=0;
  uint64_t visits=0, signature=0;
  double seconds=0;
};
static void require(bool ok, const std::string& error){
  if(!ok)throw std::runtime_error(error);
}
static uint64_t fingerprint(const char* path){
  std::ifstream in(path,std::ios::binary); require(bool(in),std::string("Cannot read ")+path);
  uint64_t h=14695981039346656037ULL;
  for(char c;in.get(c);)h=(h^static_cast<unsigned char>(c))*1099511628211ULL;
  require(in.eof(),std::string("Input error ")+path); return h;
}
static std::vector<Input> loadInputs(){
  const char* file="benchmark/boards.v1.dat";
  require(fingerprint(file)==boardTag,"Board file mismatch");
  require(fingerprint("solver/net.bin")==netTag && fingerprint("solver/blind.bin")==blindTag,"Model mismatch");
  std::ifstream in(file); std::vector<Input> all;
  std::set<int> ids;
  for(int i=0;i<1280;i++){
    int n;Input a{};
    require(bool(in>>a.id>>n)&&a.id>=0&&a.id<1280&&ids.insert(a.id).second&&n>0&&n<=MAXN,"Invalid board");
    for(int k=0;k<n;k++){Pos p{};int t;
      require(bool(in>>p.x>>p.y>>p.z>>t)&&t>=0&&t<MAXT,"Invalid tile");
      a.board.b.pos.push_back(p);a.board.type.push_back(t);
    }
    all.push_back(std::move(a));
  }
  in>>std::ws;require(in.eof(),"Unexpected trailing data");return all;
}
static Result measure(const std::vector<Input>& data,int first,int count,int jobs,const Models* net,
                      const fs::path& dir,int repeat){
  Budget b;b.threads=1;b.millis=0;b.rollouts=240;b.hard=10;b.most=12;
  std::vector<Score> output(count);
  int done=0;std::mutex mu;
  const auto start=Clock::now();
  share(jobs,count,[&](int i){
    const auto& p=data.at(first+i);
    output[i]=one(p.board,p.id,net,b);
    std::lock_guard<std::mutex> lock(mu);
    ++done;
    if(repeat && count>=80 && (done%40==0 || done==count))
      std::cout<<"  Round "<<repeat<<"   "<<done<<"/"<<count<<std::endl;
  });
  Result r;
  r.seconds=std::chrono::duration<double>(Clock::now()-start).count();
  require(r.seconds>0,"Clock error");
  std::ofstream csv;
  if(repeat){
    csv.open(dir/("round-"+std::to_string(repeat)+".csv"));
    csv<<"case,n,win,steps,looks,blocked,invalid,path,visits_incl_review,ms,mae,neat,real,seen,blind,review,change\n";
  }
  for(int i=0;i<count;i++){
    const auto& a=output[i];
    require(a.n>0 && a.looks>0 && a.steps<=a.n && a.won==(a.steps==a.n),"Incomplete case");
    r.steps+=a.steps;r.wins+=a.won;r.decisions+=a.looks;r.visits+=a.sims;
    r.invalid+=a.bad;r.reviews+=a.review;
    r.signature=r.signature*0x9e3779b97f4a7c15ULL+a.path;
    if(repeat)csv<<a.line(data[first+i].id);
  }
  if(repeat){csv.close();require(bool(csv),"Cannot write details");}
  require(!r.invalid,"Illegal move detected");return r;
}
static int run(int argc,char** argv){
  int jobs=8,count=80,repeats=3;
  for(int i=1;i<argc;i++){
    std::string s=argv[i];
    if(s=="--quick"){count=20;repeats=1;}
    else if(s=="--smoke"){count=2;repeats=1;}
    else if(s=="--full"){count=1280;repeats=1;}
    else if(s=="--jobs" && i+1<argc){
      std::string v=argv[++i];const char* end=v.data()+v.size();
      auto x=std::from_chars(v.data(),end,jobs);
      require(x.ec==std::errc()&&x.ptr==end&&jobs>0&&jobs<=32,"Choose 1 to 32 jobs");
    } else if(s=="--help"){
      std::cout<<"benchmark [--smoke | --quick | --full] [--jobs 1..32]\nDefault: 8 jobs, 3 x 80 boards, 240 base rollouts.\n";return 0;
    } else throw std::runtime_error("Unknown option. Use --help");
  }
  auto all=loadInputs();
  auto net=std::make_unique<Models>();require(net->load("solver/net.bin"),"Model load failed");
  const fs::path base="out/benchmarks";
  fs::create_directories(base);
  const auto time=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  fs::path dir=base/("run-"+std::to_string(time));
  require(fs::create_directory(dir),"Cannot create results directory");
  std::cout<<"Sheep CPU v1  "<<codeVersion<<"  "<<jobs<<" jobs  "<<repeats<<" x "<<count
           <<" boards  240 base rollouts\nCompiler: "<<__VERSION__<<"\n";
  std::cout<<"Checking model and warming up..."<<std::endl;
  measure(all,1200,count==2?1:8,jobs,net.get(),dir,0);
  std::vector<Result> results;
  std::ostringstream log;
  log<<std::fixed<<std::setprecision(6)<<"version,jobs,cases,repeat,seconds,games_min,visits_s,steps_s,steps,decisions,reviews,visits,wins,invalid,path\n";
  auto row=[&](const Result&r,const std::string& label){
    log<<codeVersion<<','<<jobs<<','<<count<<','<<label<<','<<r.seconds<<','<<60.*count/r.seconds<<','
       <<r.visits/r.seconds<<','<<r.steps/r.seconds<<','<<r.steps<<','<<r.decisions<<','<<r.reviews<<','
       <<r.visits<<','<<r.wins<<','<<r.invalid<<','<<r.signature<<'\n';
  };
  for(int k=1;k<=repeats;k++){
    auto r=measure(all,0,count,jobs,net.get(),dir,k);
    if(!results.empty())require(r.signature==results.front().signature && r.visits==results.front().visits,
                                "Repeated runs disagree. Do not use this result.");
    std::cout<<std::fixed<<std::setprecision(2)<<"Round "<<k<<"  "<<r.seconds<<" s  "
             <<60.*count/r.seconds<<" games/min  "<<r.wins<<" wins  "<<r.invalid<<" invalid\n"<<std::flush;
    row(r,std::to_string(k));results.push_back(r);
  }
  std::sort(results.begin(),results.end(),[](const auto&a,const auto&b){return a.seconds<b.seconds;});
  const Result& m=results[repeats/2];row(m,"median");
  std::ofstream summary(dir/"summary.csv");summary<<log.str();summary.close();require(bool(summary),"Write failed");
  std::ostringstream text;
  text<<std::fixed<<std::setprecision(2)<<"CPU v1 "<<codeVersion<<" | "<<jobs<<" jobs | "<<repeats<<" x "<<count<<" boards\n"
      <<"Median "<<m.seconds<<" s | "<<60.*count/m.seconds<<" games/min | "<<m.visits/m.seconds
      <<" visits/s | "<<m.steps/m.seconds<<" steps/s\n"<<m.wins<<" wins | "<<m.steps<<" steps | "<<m.visits
      <<" visits | "<<m.invalid<<" invalid | path "<<m.signature<<"\n";
  if(count==80 && repeats==3){
    std::ifstream ref("benchmark/reference/m1-pro.txt");
    std::string rev;double sec=0;uint64_t visits=0,path=0;
    if(ref>>rev>>sec>>visits>>path && rev==codeVersion && sec>0 && visits>0){
      text<<"vs Mac M1 Pro (8 jobs): "<<sec/m.seconds<<"x games/min | "<<(sec/m.seconds)*(double(m.visits)/visits)<<"x visits/s\n";
      if(path!=m.signature || visits!=m.visits)
        text<<"Search paths differ across builds. Compare both rates, not just elapsed time.\n";
    }
  }
  std::ofstream info(dir/"result.txt");info<<text.str();info.close();require(bool(info),"Write failed");
  std::cout<<"\n"<<text.str()<<"Output: "<<dir.generic_string()<<"/\n";
  return 0;
}
int main(int argc,char** argv){
  try{return run(argc,argv);}
  catch(const std::exception& e){std::cerr<<"Benchmark failed: "<<e.what()<<'\n';return 2;}
}
